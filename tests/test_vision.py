"""Unit tests for the pure-MLX Qwen3.5 vision tower and precision gating."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

from d3_edge_mlx.vision import (
    D3VisionTower,
    load_d3_vision,
    preprocess_images,
    smart_resize,
    supports_vision,
)

MODEL_DIR = Path.home() / "models" / "d3-edge"


class VisionGatingTests(unittest.TestCase):
    def test_supports_vision_precision_gate(self) -> None:
        self.assertTrue(supports_vision(None))
        self.assertTrue(supports_vision("none"))
        self.assertTrue(supports_vision(8))
        self.assertTrue(supports_vision("8"))
        self.assertFalse(supports_vision(4))
        self.assertFalse(supports_vision("4"))
        self.assertFalse(supports_vision("mixed"))
        self.assertFalse(supports_vision("4+8"))

    def test_smart_resize_divisible_by_factor(self) -> None:
        h, w = smart_resize(500, 300, factor=32, min_pixels=65_536, max_pixels=1_600_000)
        self.assertEqual(h % 32, 0)
        self.assertEqual(w % 32, 0)
        self.assertGreaterEqual(h * w, 65_536)
        self.assertLessEqual(h * w, 1_600_000)

    def test_preprocess_images_shape(self) -> None:
        img = Image.new("RGB", (256, 256), color=(120, 180, 240))
        patches, grids = preprocess_images([img])
        self.assertEqual(grids, [(1, 16, 16)])
        self.assertEqual(tuple(patches.shape), (256, 3 * 2 * 16 * 16))


@unittest.skipUnless(MODEL_DIR.is_dir(), "local ~/models/d3-edge checkpoint required")
class VisionCheckpointTests(unittest.TestCase):
    def test_load_gate_with_real_checkpoint(self) -> None:
        config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        self.assertIsNone(load_d3_vision(MODEL_DIR, config, quantize_bits=4))
        self.assertIsNone(load_d3_vision(MODEL_DIR, config, quantize_bits="mixed"))
        tower = load_d3_vision(MODEL_DIR, config, quantize_bits=8)
        self.assertIsInstance(tower, D3VisionTower)


if __name__ == "__main__":
    unittest.main()
