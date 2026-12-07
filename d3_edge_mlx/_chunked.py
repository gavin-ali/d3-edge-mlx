"""Chunked (blockwise-parallel) gated-delta-rule prefill.

The stock ``gated_delta_update`` in ``mlx_lm`` dispatches to a Metal kernel that
runs the recurrence as a strictly serial ``for t in 0..T`` scan inside one
threadgroup, so a ~200-token prompt costs ~13 ms per linear layer on M3 Max --
about 87% of a 91 ms forward for this 12-layer backbone.

The delta rule admits a chunked form: inside a chunk every write is resolved
with a triangular solve (WY representation), and chunks exchange only the
carried state. Sequential steps drop from T to T/chunk_size.

Recurrence (matches ``mlx_lm``'s reference ops implementation)::

    S_t = g_t * S_{t-1} + beta_t * (v_t - g_t * S_{t-1} @ k_t) * k_t^T
    y_t = S_t @ q_t

Chunk-local algebra (positions i, j inside a chunk; ``gc = cumsum(log g)``;
``decay(i,j) = exp(gc_j - gc_i)`` is the decay of write i as seen at j)::

    p_j    = exp(gc_j)
    A[j,i] = beta_j * (k_j . k_i) * decay(i,j)          (i < j, strictly lower)
    d      = (I + A)^{-1} @ (beta * v - beta * p * (k @ S0^T))
    y_j    = p_j * (S0 @ q_j) + sum_{i<=j} decay(i,j) * (q_j . k_i) * d_i
    S_end  = p_C * S0 + sum_j decay(j,C) * d_j * k_j^T

``(I + A)^{-1}`` is applied blockwise: the chunk is split into ``SUB_SIZE``
sub-blocks, each diagonal block is inverted exactly by doubling --
``(I+X)^{-1} = (I-X)(I+X^2)(I+X^4)..`` for strictly-lower X (nilpotent, so the
product terminates) -- and off-diagonal coupling is resolved by block forward
substitution. Doubling a full 64x64 system is exact in infinite precision but
explodes in fp32 (A^32 entries reach ~1e18 and cancel catastrophically);
16x16 diagonal blocks keep intermediates ~1e4.

Mask semantics: a masked step is a state no-op (gamma=1, beta=0), matching the
ops reference's ``state = where(mask, state, old_state)``. One deliberate
deviation: the ops reference computes ``y`` from the *phantom* pre-restore
update, while this path reports the carried state read -- masked-position
``y`` therefore differs, but those positions are dead downstream (left-padded
sequences, key-masked attention, last-token readout), so logits are identical.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
try:
    from mlx_lm.layers.recurrent import compute_g
except ImportError:
    from mlx_lm.models.gated_delta import compute_g

CHUNK_SIZE = 64
SUB_SIZE = 16


def _diag_block_inverse(A: mx.array, sub: int) -> mx.array:
    """Exact inverses of the ``(I + A_ii)`` diagonal sub-blocks of ``A``.

    ``A``: [..., C, C] strictly lower. Returns [..., C//sub, sub, sub] where
    entry i is ``(I + A_ii)^{-1}`` via doubling (X^sub == 0 terminates it).
    """
    c = A.shape[-1]
    nb = c // sub
    blocks = mx.stack(
        [A[..., i * sub : (i + 1) * sub, i * sub : (i + 1) * sub] for i in range(nb)],
        axis=-3,
    )  # [..., nb, sub, sub]
    T = -blocks
    Xpow = blocks @ blocks
    p = 2
    while p < sub:
        T = T + Xpow + Xpow @ T
        Xpow = Xpow @ Xpow
        p *= 2
    eye = mx.eye(sub, dtype=A.dtype)
    return eye + T


def _apply_tri_inverse(A: mx.array, rhs: mx.array, sub: int = SUB_SIZE) -> mx.array:
    """Return ``(I + A)^{-1} @ rhs`` for strictly-lower-triangular ``A``.

    Blocked forward substitution over ``sub``-sized diagonal blocks: stable
    in fp32 where the flat doubling product is not.
    """
    c = A.shape[-1]
    nb = (c + sub - 1) // sub
    width = nb * sub
    if width != c:
        A = mx.pad(A, [(0, 0)] * (A.ndim - 2) + [(0, width - c), (0, width - c)])
        rhs = mx.pad(rhs, [(0, 0)] * (rhs.ndim - 2) + [(0, width - c), (0, 0)])

    T = _diag_block_inverse(A, sub)  # [..., nb, sub, sub]
    ds = []
    for i in range(nb):
        ri = rhs[..., i * sub : (i + 1) * sub, :]
        if i > 0:
            off = A[..., i * sub : (i + 1) * sub, : i * sub]  # [..., sub, i*sub]
            prev = mx.concatenate(ds, axis=-2)  # [..., i*sub, Dv]
            ri = ri - off @ prev
        ds.append(T[..., i, :, :] @ ri)
    d = mx.concatenate(ds, axis=-2)
    return d[..., :c, :]


def chunked_gated_delta_prefill(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    chunk_size: int = CHUNK_SIZE,
) -> Tuple[mx.array, mx.array]:
    """Chunked equivalent of ``gated_delta_ops`` (prefill, serial over chunks).

    Shapes (same contract as ``gated_delta_ops``):
      - q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]
      - g: [B, T, Hv] per-step decay rate in (0, 1]; beta: [B, T, Hv]
      - state: [B, Hv, Dv, Dk] or None
      - mask: [B, T] bool, True = real token
    Returns: y [B, T, Hv, Dv] (input dtype), state [B, Hv, Dv, Dk] (float32).
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2], v.shape[-1]
    out_dtype = q.dtype

    if mask is not None:
        m = mask[..., None]
        g = mx.where(m, g, mx.ones_like(g))
        beta = mx.where(m, beta, mx.zeros_like(beta))

    q = q.astype(mx.float32)
    k = k.astype(mx.float32)
    v = v.astype(mx.float32)
    g = g.astype(mx.float32)
    beta = beta.astype(mx.float32)

    if (repeat := Hv // Hk) > 1:
        q = mx.repeat(q, repeat, -2)
        k = mx.repeat(k, repeat, -2)

    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    # Head-major layouts for batched matmuls. ``g`` can underflow to exactly 0
    # (exp(-exp(A_log)*softplus(..)) on real weights); floored before log so
    # ``gc_j - gc_i`` never produces -inf - -inf = NaN. A floor of 1e-30 keeps
    # every real decay factor <= ~e-30, indistinguishable from 0 downstream.
    logg = mx.log(mx.maximum(g, 1e-30)).swapaxes(1, 2)  # [B, Hv, T]
    beta = beta.swapaxes(1, 2)  # [B, Hv, T]
    q = q.swapaxes(1, 2)  # [B, Hv, T, Dk]
    k = k.swapaxes(1, 2)  # [B, Hv, T, Dk]
    v = v.swapaxes(1, 2)  # [B, Hv, T, Dv]

    ys = []
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        qc, kc, vc = q[..., s:e, :], k[..., s:e, :], v[..., s:e, :]
        gc = mx.cumsum(logg[..., s:e], axis=-1)  # [B,H,c]
        bc = beta[..., s:e]  # [B,H,c]
        p = mx.exp(gc)  # decay chunk-start -> j
        rel = gc[..., :, None] - gc[..., None, :]  # rel[j,i] = gc_j - gc_i
        dec = mx.exp(mx.tril(rel))  # decay(i,j), incl. diagonal = 1

        state_T = state.swapaxes(-1, -2)  # [B,H,Dk,Dv]
        read_k = kc @ state_T  # [B,H,c,Dv]: S0 @ k_j
        read_q = qc @ state_T  # [B,H,c,Dv]: S0 @ q_j

        kk = kc @ kc.swapaxes(-1, -2)  # [B,H,c,c]
        A = mx.tril(kk * dec * bc[..., :, None], -1)

        rhs = vc * bc[..., None] - (bc * p)[..., None] * read_k
        d = _apply_tri_inverse(A, rhs)  # [B,H,c,Dv]

        qk = qc @ kc.swapaxes(-1, -2)  # [B,H,c,c]
        y = p[..., None] * read_q + mx.tril(qk * dec) @ d  # [B,H,c,Dv]
        ys.append(y)

        tail = mx.exp(gc[..., -1:] - gc)  # decay(j -> chunk end)
        kd = kc * tail[..., None]
        state = p[..., -1:, None] * state + d.swapaxes(-1, -2) @ kd

    y = mx.concatenate(ys, axis=2).swapaxes(1, 2)  # [B,T,Hv,Dv]
    return y.astype(out_dtype), state


def gated_delta_update_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> Tuple[mx.array, mx.array]:
    """Prefill-only drop-in for ``gated_delta_update`` (default-args path).

    Supports the call signature used by ``GatedDeltaNet.__call__`` with
    ``lower_bound=None`` and ``allow_neg_eigval=False``; decode-style calls
    (non-None ``state`` cache stepping) still work but are not the fast path.
    """
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    return chunked_gated_delta_prefill(
        q, k, v, g, beta, state, mask, chunk_size=chunk_size
    )
