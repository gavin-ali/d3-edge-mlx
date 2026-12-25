"""Pure MLX Qwen3.5 text backbone and weight loader for d3-edge."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
try:
    from mlx_lm.layers.recurrent import normalize_qk
except ImportError:
    from mlx_lm.models.gated_delta import normalize_qk
try:
    from mlx_lm.models.qwen3_5.config import TextModelArgs
    from mlx_lm.models.qwen3_5.layers import GatedDeltaNet
except ImportError:
    from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
try:
    from mlx_lm.models.qwen3_next.layers import Qwen3NextAttention, Qwen3NextMLP
except ImportError:
    from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP

from ._chunked import gated_delta_update_chunked
from ._quant import normalize_quantize_bits, tail_layer_prefixes

_OFFSET_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


class ChunkedGatedDeltaNet(GatedDeltaNet):
    """GatedDeltaNet whose cache-free prefill uses the chunked parallel scan.

    ``mlx_lm``'s stock path runs the delta-rule recurrence as a serial
    one-token-per-step Metal kernel; for this decision model every call is a
    full prefill (``cache=None``), so :func:`gated_delta_update_chunked`
    resolves each 64-token block with a triangular solve and passes only the
    state across blocks. Step-by-step decode calls (``cache`` given) fall back
    to the parent implementation unchanged.
    """

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if cache is not None:
            return super().__call__(inputs, mask=mask, cache=cache)

        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        conv_state = mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim),
            dtype=inputs.dtype,
        )
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        out, _ = gated_delta_update_chunked(
            q, k, v, a, b, self.A_log, self.dt_bias, None, mask
        )

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


class D3DecoderLayer(nn.Module):
    """Single decoder layer instantiated strictly from its explicit ``layer_type``."""

    def __init__(self, args: TextModelArgs, layer_type: str):
        super().__init__()
        if layer_type == "linear_attention":
            self.is_linear = True
            self.linear_attn = ChunkedGatedDeltaNet(args)
        elif layer_type == "full_attention":
            self.is_linear = False
            self.self_attn = Qwen3NextAttention(args)
        else:
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.mlp = Qwen3NextMLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        normed = self.input_layernorm(x)
        if self.is_linear:
            r = self.linear_attn(normed, mask=mask, cache=cache)
        else:
            r = self.self_attn(normed, mask=mask, cache=cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class D3TextBackbone(nn.Module):
    """Qwen3.5 text-only backbone with explicit per-layer type wiring and non-causal/causal masking."""

    def __init__(
        self,
        args: TextModelArgs,
        layer_types: Sequence[str],
        attention_mode: str = "noncausal_full_attention",
    ):
        super().__init__()
        layer_types = list(layer_types)
        if len(layer_types) != args.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(layer_types)}) != num_hidden_layers ({args.num_hidden_layers})"
            )
        if attention_mode not in ("noncausal_full_attention", "causal"):
            raise ValueError(f"Unsupported attention_mode: {attention_mode!r}")

        self.args = args
        self.layer_types = layer_types
        self.attention_mode = attention_mode
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [D3DecoderLayer(args, lt) for lt in layer_types]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def _build_masks(
        self, seq_len: int, attention_mask: Optional[mx.array]
    ) -> tuple[Optional[Any], Optional[mx.array]]:
        if attention_mask is not None and attention_mask.dtype != mx.bool_:
            attention_mask = attention_mask.astype(mx.bool_)

        if self.attention_mode == "noncausal_full_attention":
            if attention_mask is None:
                return None, None
            return attention_mask[:, None, None, :], attention_mask

        # Causal attention mode
        if attention_mask is None:
            fa_mask: Optional[Any] = "causal" if seq_len > 1 else None
            return fa_mask, None

        causal = mx.tril(mx.ones((seq_len, seq_len), dtype=mx.bool_))
        fa_mask = causal[None, None, :, :] & attention_mask[:, None, None, :]
        return fa_mask, attention_mask

    def encode(
        self,
        input_ids: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        """Run all decoder layers and final RMSNorm, returning hidden states ``[B, L, hidden_size]``."""
        if inputs_embeds is not None:
            hidden = inputs_embeds
            seq_len = inputs_embeds.shape[1]
        elif input_ids is not None:
            hidden = self.embed_tokens(input_ids)
            seq_len = input_ids.shape[1]
        else:
            raise ValueError("Provide either input_ids or inputs_embeds")
        fa_mask, ssm_mask = self._build_masks(seq_len, attention_mask)

        for layer in self.layers:
            mask = ssm_mask if layer.is_linear else fa_mask
            hidden = layer(hidden, mask=mask, cache=None)

        return self.norm(hidden)

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        readout_weight: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        """Return final hidden states ``[B, L, D]``, or FP32 code logits ``[B, 255]`` if ``readout_weight`` is given."""
        hidden = self.encode(
            input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )
        if readout_weight is None:
            return hidden
        last_hidden = hidden[:, -1, :].astype(mx.float32)
        return last_hidden @ readout_weight.T


def load_d3_weights(
    model_dir: str | Path,
) -> tuple[dict[str, mx.array], mx.array]:
    """Load and transform d3-edge weights for ``D3TextBackbone`` and FP32 ``readout_weight``."""
    root = Path(model_dir)
    shard_paths = sorted(root.glob("model*.safetensors"))
    if not shard_paths:
        default_shard = root / "model-00001-of-00001.safetensors"
        raise FileNotFoundError(
            f"No model*.safetensors found in {root} (expected {default_shard.name})"
        )

    backbone_weights: dict[str, mx.array] = {}
    for shard_path in shard_paths:
        raw_weights = mx.load(str(shard_path))
        if not isinstance(raw_weights, dict):
            raise ValueError(f"Expected dict from {shard_path}, got {type(raw_weights)}")
        for key, value in raw_weights.items():
            if key.startswith(("visual.", "model.visual.", "mtp.")):
                continue
            if key.startswith("model.language_model."):
                key = key.removeprefix("model.language_model.")
            elif key.startswith("language_model."):
                key = key.removeprefix("language_model.")
            if key == "lm_head.weight":
                continue

            if (
                key.endswith("conv1d.weight")
                and value.ndim == 3
                and value.shape[-1] != 1
            ):
                value = value.moveaxis(2, 1)
            elif key == "norm.weight" or key.endswith(_OFFSET_NORM_SUFFIXES):
                # HF Qwen3_5RMSNorm stores (weight - 1.0); linear_attn.norm.weight is NOT offset.
                value = (value.astype(mx.float32) + 1.0).astype(value.dtype)

            backbone_weights[key] = value

    readout_path = root / "readout.safetensors"
    if not readout_path.is_file():
        raise FileNotFoundError(f"Missing readout weights: {readout_path}")
    readout_dict = mx.load(str(readout_path))
    if not isinstance(readout_dict, dict) or "weight" not in readout_dict:
        raise ValueError(f"readout.safetensors missing 'weight' tensor in {readout_path}")
    readout_weight = readout_dict["weight"].astype(mx.float32)

    return backbone_weights, readout_weight


def _quantize_backbone(
    backbone: D3TextBackbone, quantize_bits: Optional[int | str]
) -> None:
    if quantize_bits is None:
        return
    if quantize_bits in (4, 8):
        nn.quantize(backbone, group_size=64, bits=int(quantize_bits))
        return
    if quantize_bits == "mixed":
        # Keep the final 3 bidirectional full-attention layers at 8-bit and quantize
        # embeddings + earlier layers to 4-bit; filter both passes explicitly so
        # already-quantized tail modules are never touched twice.
        tail_prefixes = tail_layer_prefixes(len(backbone.layers), tail_count=3)
        nn.quantize(
            backbone,
            group_size=64,
            bits=8,
            class_predicate=lambda path, m: hasattr(m, "to_quantized")
            and path.startswith(tail_prefixes),
        )
        nn.quantize(
            backbone,
            group_size=64,
            bits=4,
            class_predicate=lambda path, m: hasattr(m, "to_quantized")
            and not path.startswith(tail_prefixes),
        )
        return
    raise ValueError(
        f"quantize_bits must be None, 4, 8, or 'mixed'; got {quantize_bits!r}"
    )


def load_d3_backbone(
    model_dir: str | Path,
    quantize_bits: Optional[int | str] = None,
) -> tuple[D3TextBackbone, mx.array, dict[str, Any], dict[str, Any]]:
    """Build ``D3TextBackbone``, load weights, optionally quantize (4, 8, or mixed), and evaluate parameters."""
    normalized_bits = normalize_quantize_bits(quantize_bits)

    root = Path(model_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    decision_config = json.loads(
        (root / "decision_config.json").read_text(encoding="utf-8")
    )

    text_cfg = config.get("text_config", config)
    layer_types = text_cfg.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise ValueError("config.json text_config.layer_types must be a non-empty list")

    text_args = TextModelArgs.from_dict(text_cfg)
    attention_mode = decision_config.get("attention_mode", "noncausal_full_attention")

    backbone = D3TextBackbone(
        text_args,
        layer_types=layer_types,
        attention_mode=attention_mode,
    )
    backbone_weights, readout_weight = load_d3_weights(root)
    backbone.load_weights(list(backbone_weights.items()), strict=True)

    _quantize_backbone(backbone, normalized_bits)

    mx.eval(backbone.parameters(), readout_weight)
    return backbone, readout_weight, config, decision_config
