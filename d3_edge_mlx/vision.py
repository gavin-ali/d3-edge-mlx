"""Pure-MLX Qwen3.5 vision tower and image preprocessing for d3-edge-mlx.

Vision loading is enabled only for 8-bit and BF16 backbones (``quantize_bits``
of ``8`` or ``None``). 4-bit and ``"mixed"`` keep the text-only footprint.
"""

from __future__ import annotations

import base64
import io
import math
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from ._quant import normalize_quantize_bits

DEFAULT_MIN_PIXELS = 65_536
DEFAULT_MAX_PIXELS = 1_600_000  # ~1.6 MP, matching upstream d3_runtime


def supports_vision(quantize_bits: Optional[int | str]) -> bool:
    """Return True when the given precision is allowed to load the vision tower."""
    normalized = normalize_quantize_bits(quantize_bits)
    return normalized is None or normalized == 8


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Resize ``(height, width)`` so both sides divide ``factor`` and pixel count fits bounds."""
    if height < 1 or width < 1:
        raise ValueError(f"Invalid image dimensions: {height}x{width}")
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def load_pil_image(value: Any) -> Image.Image:
    """Load an image from a PIL Image, local path, http(s) URL, or base64 data URL."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if not isinstance(value, (str, Path)):
        raise ValueError(
            f"Unsupported image input type {type(value).__name__}; expected path, URL, data URL, or PIL Image"
        )
    if isinstance(value, Path):
        return Image.open(value).convert("RGB")
    text = value.strip()
    if text.startswith("data:image/"):
        header, sep, payload = text.partition(",")
        if not sep or ";base64" not in header:
            raise ValueError("expected base64 data URL: data:image/<type>;base64,<data>")
        raw = base64.b64decode(payload, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if text.startswith(("http://", "https://")):
        with urllib.request.urlopen(text, timeout=30) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    path = Path(text).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    return Image.open(path).convert("RGB")


def preprocess_images(
    images: Sequence[Any],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[mx.array, list[tuple[int, int, int]]]:
    """Preprocess one or more images into packed patches and ``(grid_t, grid_h, grid_w)`` tuples."""
    if not images:
        raise ValueError("images must be non-empty")

    factor = patch_size * merge_size
    mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)

    all_patches: list[np.ndarray] = []
    grids: list[tuple[int, int, int]] = []

    for item in images:
        img = load_pil_image(item)
        orig_w, orig_h = img.size
        target_h, target_w = smart_resize(
            orig_h,
            orig_w,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if (orig_w, orig_h) != (target_w, target_h):
            img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)

        arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std  # (H, W, 3)
        arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)
        # Repeat a single frame along temporal_patch_size.
        frames = np.repeat(arr[None, :, :, :], temporal_patch_size, axis=0)  # (T, C, H, W)

        grid_t = frames.shape[0] // temporal_patch_size
        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        mh = grid_h // merge_size
        mw = grid_w // merge_size

        # Qwen3.5 spatial-merge block ordering:
        # (grid_t, t, C, mh, merge, ph, mw, merge, pw)
        # -> (grid_t, mh, mw, merge_h, merge_w, C, t, ph, pw)
        patches = frames.reshape(
            grid_t,
            temporal_patch_size,
            3,
            mh,
            merge_size,
            patch_size,
            mw,
            merge_size,
            patch_size,
        )
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(
            grid_t * grid_h * grid_w,
            3 * temporal_patch_size * patch_size * patch_size,
        )
        all_patches.append(flat)
        grids.append((grid_t, grid_h, grid_w))

    stacked = np.concatenate(all_patches, axis=0)
    return mx.array(stacked, dtype=mx.float32), grids


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_vision_rope(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    orig_dtype = q.dtype
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    cos_f = cos[:, None, :].astype(mx.float32)
    sin_f = sin[:, None, :].astype(mx.float32)
    q_embed = (qf * cos_f) + (_rotate_half(qf) * sin_f)
    k_embed = (kf * cos_f) + (_rotate_half(kf) * sin_f)
    return q_embed.astype(orig_dtype), k_embed.astype(orig_dtype)


class D3VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class D3VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.dim = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(
        self,
        hidden_states: mx.array,
        cu_seqlens: Sequence[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        seq_len = hidden_states.shape[0]
        qkv = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = _apply_vision_rope(q, k, cos, sin)

        # Transpose to (1, num_heads, seq_len, head_dim) for fast SDPA.
        q = q.transpose(1, 0, 2)[None, ...]
        k = k.transpose(1, 0, 2)[None, ...]
        v = v.transpose(1, 0, 2)[None, ...]

        outputs: list[mx.array] = []
        for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            attn = mx.fast.scaled_dot_product_attention(
                q[:, :, start:end, :],
                k[:, :, start:end, :],
                v[:, :, start:end, :],
                scale=self.scaling,
            )
            outputs.append(attn)
        out = mx.concatenate(outputs, axis=2)  # (1, num_heads, seq_len, head_dim)
        out = out[0].transpose(1, 0, 2).reshape(seq_len, self.dim)
        return self.proj(out)


class D3VisionBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = D3VisionAttention(hidden_size, num_heads)
        self.mlp = D3VisionMLP(hidden_size, intermediate_size)

    def __call__(
        self,
        x: mx.array,
        cu_seqlens: Sequence[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        x = x + self.attn(self.norm1(x), cu_seqlens, cos, sin)
        return x + self.mlp(self.norm2(x))


class D3VisionPatchEmbed(nn.Module):
    """Non-overlapping 3D patch projection implemented as a Linear layer."""

    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden_size, bias=True)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches.astype(self.proj.weight.dtype))


class D3VisionPatchMerger(nn.Module):
    def __init__(self, hidden_size: int, spatial_merge_size: int, out_hidden_size: int):
        super().__init__()
        self.merged_dim = hidden_size * (spatial_merge_size**2)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True)
        self.linear_fc2 = nn.Linear(self.merged_dim, out_hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(-1, self.merged_dim)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class D3VisionTower(nn.Module):
    """Pure-MLX Qwen3.5 vision encoder matching ``visual.*`` checkpoint tensors."""

    def __init__(self, vision_config: Mapping[str, Any]):
        super().__init__()
        self.hidden_size = int(vision_config["hidden_size"])
        self.intermediate_size = int(vision_config["intermediate_size"])
        self.num_heads = int(vision_config["num_heads"])
        self.depth = int(vision_config["depth"])
        self.patch_size = int(vision_config["patch_size"])
        self.temporal_patch_size = int(vision_config["temporal_patch_size"])
        self.spatial_merge_size = int(vision_config["spatial_merge_size"])
        self.in_channels = int(vision_config.get("in_channels", 3))
        self.out_hidden_size = int(vision_config["out_hidden_size"])
        self.num_position_embeddings = int(vision_config["num_position_embeddings"])
        self.num_grid_per_side = int(round(math.sqrt(self.num_position_embeddings)))
        rope_params = vision_config.get("rope_parameters", {})
        self.rope_theta = float(rope_params.get("rope_theta", 10000.0))

        head_dim = self.hidden_size // self.num_heads
        spatial_dim = head_dim // 2
        self._inv_freq = 1.0 / (
            self.rope_theta ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / spatial_dim)
        )

        patch_features = (
            self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        )
        self.patch_embed = D3VisionPatchEmbed(patch_features, self.hidden_size)
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)
        self.blocks = [
            D3VisionBlock(self.hidden_size, self.intermediate_size, self.num_heads)
            for _ in range(self.depth)
        ]
        self.merger = D3VisionPatchMerger(
            self.hidden_size, self.spatial_merge_size, self.out_hidden_size
        )

    def _grid_positions(self, grids: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """Build ``(total_patches, 2)`` (h, w) coords in spatial-merge block order."""
        m = self.spatial_merge_size
        parts: list[np.ndarray] = []
        for t, h, w in grids:
            mh, mw = h // m, w // m
            hpos = np.arange(h)[:, None].repeat(w, axis=1)
            wpos = np.arange(w)[None, :].repeat(h, axis=0)
            hpos = hpos.reshape(mh, m, mw, m).transpose(0, 2, 1, 3).reshape(-1)
            wpos = wpos.reshape(mh, m, mw, m).transpose(0, 2, 1, 3).reshape(-1)
            hw = np.stack([hpos, wpos], axis=-1)
            parts.append(np.tile(hw, (t, 1)))
        return np.concatenate(parts, axis=0)

    def _position_embeddings(self, position_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        freqs = position_ids[:, :, None].astype(np.float32) * self._inv_freq[None, None, :]
        freqs = freqs.reshape(freqs.shape[0], -1)  # (N, head_dim // 2)
        freqs = np.concatenate([freqs, freqs], axis=-1)  # (N, head_dim)
        return mx.array(np.cos(freqs), dtype=mx.float32), mx.array(
            np.sin(freqs), dtype=mx.float32
        )

    def _interpolated_pos_embed(
        self, grids: Sequence[tuple[int, int, int]], dtype: mx.Dtype
    ) -> mx.array:
        m = self.spatial_merge_size
        side = self.num_grid_per_side
        all_idx: list[np.ndarray] = []
        all_wt: list[np.ndarray] = []

        for t, h, w in grids:
            h_idxs = np.linspace(0, side - 1, h, dtype=np.float32)
            w_idxs = np.linspace(0, side - 1, w, dtype=np.float32)
            h_floor = np.floor(h_idxs).astype(np.int32)
            w_floor = np.floor(w_idxs).astype(np.int32)
            h_ceil = np.clip(h_floor + 1, 0, side - 1)
            w_ceil = np.clip(w_floor + 1, 0, side - 1)
            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            i00 = (h_floor[:, None] * side + w_floor[None, :])
            i01 = (h_floor[:, None] * side + w_ceil[None, :])
            i10 = (h_ceil[:, None] * side + w_floor[None, :])
            i11 = (h_ceil[:, None] * side + w_ceil[None, :])

            w00 = (1.0 - dh[:, None]) * (1.0 - dw[None, :])
            w01 = (1.0 - dh[:, None]) * dw[None, :]
            w10 = dh[:, None] * (1.0 - dw[None, :])
            w11 = dh[:, None] * dw[None, :]

            idx = np.stack([i00, i01, i10, i11], axis=-1)  # (h, w, 4)
            wt = np.stack([w00, w01, w10, w11], axis=-1)  # (h, w, 4)

            mh, mw = h // m, w // m
            idx = idx.reshape(mh, m, mw, m, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 4)
            wt = wt.reshape(mh, m, mw, m, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 4)
            all_idx.append(np.tile(idx, (t, 1)))
            all_wt.append(np.tile(wt, (t, 1)))

        idx_mx = mx.array(np.concatenate(all_idx, axis=0), dtype=mx.int32)
        wt_mx = mx.array(np.concatenate(all_wt, axis=0), dtype=mx.float32)
        gathered = self.pos_embed(idx_mx).astype(mx.float32)  # (N, 4, D)
        pos = (gathered * wt_mx[:, :, None]).sum(axis=1)
        return pos.astype(dtype)

    def __call__(
        self, patches: mx.array, grids: Sequence[tuple[int, int, int]]
    ) -> mx.array:
        """Encode packed patches into merged visual tokens ``[total_merged, out_hidden_size]``."""
        hidden = self.patch_embed(patches)
        hidden = hidden + self._interpolated_pos_embed(grids, hidden.dtype)

        position_ids = self._grid_positions(grids)
        cos, sin = self._position_embeddings(position_ids)

        cu_seqlens = [0]
        for t, h, w in grids:
            cu_seqlens.append(cu_seqlens[-1] + t * h * w)

        for block in self.blocks:
            hidden = block(hidden, cu_seqlens, cos, sin)

        return self.merger(hidden)


def load_d3_vision_weights(model_dir: str | Path) -> dict[str, mx.array]:
    """Load and adapt ``visual.*`` tensors from ``model*.safetensors``."""
    root = Path(model_dir)
    shard_paths = sorted(root.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model*.safetensors found in {root}")

    weights: dict[str, mx.array] = {}
    for shard_path in shard_paths:
        raw_weights = mx.load(str(shard_path))
        if not isinstance(raw_weights, dict):
            raise ValueError(f"Expected dict from {shard_path}, got {type(raw_weights)}")
        for key, value in raw_weights.items():
            if key.startswith("model.visual."):
                new_key = key.removeprefix("model.visual.")
            elif key.startswith("visual."):
                new_key = key.removeprefix("visual.")
            else:
                continue
            if new_key == "patch_embed.proj.weight" and value.ndim == 5:
                value = value.reshape(value.shape[0], -1)
            weights[new_key] = value
    if not weights:
        raise ValueError(f"No visual.* weights found in {root}")
    return weights


def load_d3_vision(
    model_dir: str | Path,
    config: Mapping[str, Any],
    *,
    quantize_bits: Optional[int | str] = None,
) -> Optional[D3VisionTower]:
    """Load ``D3VisionTower`` for 8-bit/BF16 only; return ``None`` for 4-bit/mixed."""
    if not supports_vision(quantize_bits):
        return None
    vision_config = config.get("vision_config")
    if not isinstance(vision_config, Mapping):
        return None
    tower = D3VisionTower(vision_config)
    weights = load_d3_vision_weights(model_dir)
    tower.load_weights(list(weights.items()), strict=True)
    mx.eval(tower.parameters())
    return tower
