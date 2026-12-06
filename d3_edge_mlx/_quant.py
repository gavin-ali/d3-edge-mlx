"""Pure-Python quantization and temperature parameter normalization helpers."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from typing import Any, Optional


def normalize_quantize_bits(
    quantize_bits: Optional[int | str],
) -> Optional[int | str]:
    """Normalize ``quantize_bits`` into ``None``, ``4``, ``8``, or ``'mixed'``."""
    if quantize_bits is None:
        return None
    if isinstance(quantize_bits, bool):
        raise ValueError(
            f"quantize_bits must be None, 4, 8, or 'mixed'; got {quantize_bits!r}"
        )
    if isinstance(quantize_bits, int):
        if quantize_bits in (4, 8):
            return quantize_bits
        raise ValueError(
            f"quantize_bits must be None, 4, 8, or 'mixed'; got {quantize_bits!r}"
        )
    if isinstance(quantize_bits, str):
        token = quantize_bits.strip().lower()
        if token == "none":
            return None
        if token in ("4", "8"):
            return int(token)
        if token in ("mixed", "4+8"):
            return "mixed"
    raise ValueError(
        f"quantize_bits must be None, 4, 8, or 'mixed'; got {quantize_bits!r}"
    )


def resolve_temperature(
    temperature: Optional[float],
    decision_config: Optional[Mapping[str, Any]] = None,
) -> float:
    """Resolve and validate positive finite softmax temperature."""
    raw: Any
    if temperature is None:
        raw = 1.0 if decision_config is None else decision_config.get("temperature", 1.0)
    else:
        raw = temperature
    if isinstance(raw, bool):
        raise ValueError(f"temperature must be finite and positive, got {raw!r}")
    try:
        resolved = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"temperature must be finite and positive, got {raw!r}"
        ) from exc
    if not (math.isfinite(resolved) and resolved > 0.0):
        raise ValueError(f"temperature must be finite and positive, got {resolved}")
    return resolved


def tail_layer_prefixes(num_layers: int, tail_count: int = 3) -> tuple[str, ...]:
    """Return module-path prefixes for the final ``tail_count`` decoder layers."""
    if num_layers < 0 or tail_count < 0:
        raise ValueError(
            f"num_layers and tail_count must be non-negative, got {num_layers}, {tail_count}"
        )
    start = max(0, num_layers - tail_count)
    return tuple(f"layers.{idx}." for idx in range(start, num_layers))


def parse_quantize_bits_arg(value: str) -> Optional[int | str]:
    """Argparse converter accepting ``none``, ``4``, ``8``, ``mixed``, or ``4+8``."""
    try:
        return normalize_quantize_bits(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_positive_float_arg(value: str) -> float:
    """Argparse converter accepting finite strictly positive floats."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected positive finite number, got {value!r}"
        ) from exc
    if not (math.isfinite(parsed) and parsed > 0.0):
        raise argparse.ArgumentTypeError(
            f"Expected positive finite number, got {value!r}"
        )
    return parsed
