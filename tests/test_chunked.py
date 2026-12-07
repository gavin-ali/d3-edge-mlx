"""Numerical parity tests for d3_edge_mlx._chunked vs mlx_lm's gated_delta_ops."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlx.core as mx
try:
    from mlx_lm.layers.recurrent import gated_delta_ops
except ImportError:
    from mlx_lm.models.gated_delta import gated_delta_ops

from d3_edge_mlx._chunked import chunked_gated_delta_prefill


def _l2_normalize(x: mx.array, eps: float = 1e-6) -> mx.array:
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


def _make_inputs(
    *,
    seed: int,
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    with_state: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
    mx.random.seed(seed)
    q = _l2_normalize(mx.random.normal(shape=(B, T, Hk, Dk), dtype=mx.float32))
    k = _l2_normalize(mx.random.normal(shape=(B, T, Hk, Dk), dtype=mx.float32))
    v = mx.random.normal(shape=(B, T, Hv, Dv), dtype=mx.float32)
    g = mx.random.uniform(low=0.01, high=0.99, shape=(B, T, Hv), dtype=mx.float32)
    beta = mx.random.uniform(low=0.01, high=0.99, shape=(B, T, Hv), dtype=mx.float32)
    state = (
        mx.random.normal(shape=(B, Hv, Dv, Dk), dtype=mx.float32)
        if with_state
        else None
    )
    return q, k, v, g, beta, state


class TestChunkedGatedDeltaPrefill(unittest.TestCase):
    def _assert_matches_ops(
        self,
        *,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        chunk_size: int = 64,
        tol: float = 1e-4,
    ) -> None:
        y_ref, state_ref = gated_delta_ops(q, k, v, g, beta, state=state, mask=mask)
        y_got, state_got = chunked_gated_delta_prefill(
            q, k, v, g, beta, state=state, mask=mask, chunk_size=chunk_size
        )
        mx.eval(y_ref, state_ref, y_got, state_got)

        self.assertEqual(y_got.dtype, q.dtype)
        self.assertEqual(state_got.dtype, mx.float32)
        self.assertEqual(y_got.shape, y_ref.shape)
        self.assertEqual(state_got.shape, state_ref.shape)

        self.assertFalse(mx.any(mx.isnan(y_got)).item())
        self.assertFalse(mx.any(mx.isinf(y_got)).item())
        self.assertFalse(mx.any(mx.isnan(state_got)).item())
        self.assertFalse(mx.any(mx.isinf(state_got)).item())

        if mask is None:
            max_err_y = mx.max(mx.abs(y_got - y_ref)).item()
        else:
            diff_y = mx.where(mask[..., None, None], mx.abs(y_got - y_ref), 0.0)
            max_err_y = mx.max(diff_y).item()
        max_err_s = mx.max(mx.abs(state_got - state_ref)).item()

        self.assertLess(max_err_y, tol)
        self.assertLess(max_err_s, tol)

    def test_1_short_sequence_smaller_than_chunk(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=101, B=1, T=17, Hk=4, Hv=4, Dk=32, Dv=32
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_2_exact_chunk_boundary(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=102, B=1, T=64, Hk=4, Hv=4, Dk=32, Dv=32
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_3_multi_chunk_plus_tail(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=103, B=1, T=206, Hk=4, Hv=4, Dk=32, Dv=32
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_4_batched_multi_chunk(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=104, B=3, T=130, Hk=4, Hv=4, Dk=32, Dv=32
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_5_grouped_value_heads(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=105, B=2, T=100, Hk=4, Hv=8, Dk=32, Dv=32
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_6_nonzero_initial_state(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=106, B=2, T=95, Hk=4, Hv=4, Dk=32, Dv=32, with_state=True
        )
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )

    def test_7_left_padded_mask(self) -> None:
        B, T = 2, 140
        q, k, v, g, beta, state = _make_inputs(
            seed=107, B=B, T=T, Hk=4, Hv=4, Dk=32, Dv=32
        )
        pos = mx.arange(T)[None, :]
        mask = pos >= mx.array([[13], [0]])
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, mask=mask, chunk_size=64
        )

    def test_8_mixed_mask_smaller_chunk(self) -> None:
        B, T = 2, 77
        q, k, v, g, beta, state = _make_inputs(
            seed=108, B=B, T=T, Hk=4, Hv=4, Dk=32, Dv=32
        )
        row0 = [False] * 5 + [True] * 25 + [False] * 3 + [True] * 40 + [False] * 4
        row1 = [True] * 10 + [False] * 7 + [True] * 30 + [False] * 2 + [True] * 28
        mask = mx.array([row0, row1], dtype=mx.bool_)
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, mask=mask, chunk_size=32
        )

    def test_9_extreme_decay_zero_entries(self) -> None:
        q, k, v, g, beta, state = _make_inputs(
            seed=109, B=1, T=90, Hk=4, Hv=4, Dk=32, Dv=32
        )
        t_idx = mx.arange(90)[None, :, None]
        zero_mask = (t_idx == 0) | (t_idx == 15) | (t_idx == 63) | (t_idx == 64) | (t_idx == 89)
        g = mx.where(zero_mask, mx.zeros_like(g), g)
        self._assert_matches_ops(
            q=q, k=k, v=v, g=g, beta=beta, state=state, chunk_size=64
        )


if __name__ == "__main__":
    unittest.main()
