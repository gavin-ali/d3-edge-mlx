"""Pure MLX port of vllm-sr/d3-edge System One typed-decision runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime import D3EdgeMLX, load

__all__ = ["D3EdgeMLX", "load"]


def __getattr__(name: str) -> Any:
    # Lazy import so pure-Python modules (e.g. d3_edge_mlx.format) can be imported
    # without initializing mlx.core / Metal.
    if name in ("D3EdgeMLX", "load"):
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
