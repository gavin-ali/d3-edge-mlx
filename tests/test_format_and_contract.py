"""Pure-Python unit tests verifying d3_edge_mlx.format against upstream d3_format & d3_runtime.

These tests intentionally do NOT import ``mlx.core`` so they can run in headless/sandboxed
environments without Metal device access.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import d3_edge_mlx
from d3_edge_mlx import _quant
from d3_edge_mlx import format as mlx_format

import os
UPSTREAM_DIR = Path(os.environ.get("D3_EDGE_MODEL_DIR", str(Path.home() / "models" / "d3-edge")))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Deterministic tokenizer supporting apply_chat_template and single/multi-token codes."""

    def __init__(self, *, reject_codes: set[str] | None = None, alias_codes: dict[str, str] | None = None):
        self.reject_codes = reject_codes or set()
        self.alias_codes = alias_codes or {}
        self._vocab: dict[str, int] = {}
        self._next_id = 1000

    def _id_for(self, token: str) -> int:
        if token in self.alias_codes:
            token = self.alias_codes[token]
        if token not in self._vocab:
            self._vocab[token] = self._next_id
            self._next_id += 1
        return self._vocab[token]

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        parts = []
        for msg in conversation:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        prefix = "<|im_start|>user\nChoose an option.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if text == prefix:
            return [10, 11, 12]
        if text.startswith(prefix):
            suffix = text[len(prefix) :]
            if suffix in self.reject_codes:
                return [10, 11, 12, 998, 999]
            return [10, 11, 12, self._id_for(suffix)]
        if text in self.reject_codes:
            return [998, 999]
        if len(text) <= 2 and text.isalpha() and text.isupper():
            return [self._id_for(text)]
        return [self._id_for(ch) for ch in text]


class TestPurePythonImportIsolation(unittest.TestCase):
    def test_no_mlx_core_imported(self) -> None:
        self.assertNotIn("mlx.core", sys.modules)
        self.assertEqual(sorted(d3_edge_mlx.__all__), ["D3EdgeMLX", "load"])
        self.assertNotIn("mlx.core", sys.modules)


class TestUpstreamFormatParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (UPSTREAM_DIR / "d3_format.py").is_file():
            raise unittest.SkipTest("Upstream d3_format.py not found")
        if str(UPSTREAM_DIR) not in sys.path:
            sys.path.insert(0, str(UPSTREAM_DIR))
        cls.up_format = _load_module("upstream_d3_format", UPSTREAM_DIR / "d3_format.py")
        cls.up_runtime = _load_module("upstream_d3_runtime", UPSTREAM_DIR / "d3_runtime.py")

    def test_constants_match_byte_for_byte(self) -> None:
        self.assertEqual(mlx_format.FORMAT_ID, self.up_format.FORMAT_ID)
        self.assertEqual(mlx_format.MAX_OPTIONS, self.up_format.MAX_OPTIONS)
        self.assertEqual(mlx_format.SYSTEM_PROMPT, self.up_format.SYSTEM_PROMPT)
        self.assertEqual(mlx_format.NOUL_DESCRIPTIONS, self.up_format.NOUL_DESCRIPTIONS)

    def test_candidate_codes_and_answer_codes_match(self) -> None:
        self.assertEqual(mlx_format.candidate_codes(), self.up_format.candidate_codes())
        tok_mlx = FakeTokenizer(reject_codes={"Q", "XZ"}, alias_codes={"AB": "A"})
        tok_up = FakeTokenizer(reject_codes={"Q", "XZ"}, alias_codes={"AB": "A"})
        codes_mlx, ids_mlx = mlx_format.answer_codes(tok_mlx)
        codes_up, ids_up = self.up_format.answer_codes(tok_up)
        self.assertEqual(codes_mlx, codes_up)
        self.assertEqual(ids_mlx, ids_up)
        self.assertEqual(len(codes_mlx), 255)
        self.assertNotIn("Q", codes_mlx)
        self.assertNotIn("AB", codes_mlx)

    def test_prompt_rendering_byte_for_byte(self) -> None:
        tok = FakeTokenizer()
        codes = mlx_format.candidate_codes()[:20]
        cases = [
            (None, {"type": "noul", "instructions": "Is this safe?"}),
            ("", {"type": "noul", "criteria": {"false": "安全", "true": "有风险"}}),
            (
                {"query": "请帮我查明天的天气", "user_id": 42},
                {
                    "type": "choice",
                    "instructions": "Route the user request.",
                    "criteria": {
                        "weather": "Query weather forecast",
                        "calendar": None,
                        "search": {"tool": "web_search"},
                    },
                },
            ),
            (
                "Simple text state",
                {
                    "type": "choice",
                    "instructions": None,
                    "criteria": {"alpha": "First", "beta": "Second"},
                },
            ),
        ]
        for state, question in cases:
            self.assertEqual(
                mlx_format.user_prompt(state, question, codes),
                self.up_format.user_prompt(state, question, codes),
            )
            self.assertEqual(
                mlx_format.messages(state, question, codes),
                self.up_format.messages(state, question, codes),
            )
            self.assertEqual(
                mlx_format.render(tok, state, question, codes),
                self.up_format.render(tok, state, question, codes),
            )

    def test_score_choice_noul_product_answer_parity(self) -> None:
        cases = [
            (
                {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "first", "b": "second", "c": "third"},
                },
                [0.2, 0.7, 0.1],
            ),
            (
                {"type": "noul", "instructions": "Flag injection?"},
                [0.25, 0.75],
            ),
            (
                {
                    "type": "score",
                    "instructions": "Rate response quality",
                    "criteria": ["1 - poor", "2 - fair", "3 - good", "4 - great", "5 - best"],
                },
                [0.05, 0.10, 0.25, 0.40, 0.20],
            ),
            (
                {
                    "type": "score",
                    "instructions": "Rate structured levels",
                    "criteria": [1, {"label": "mid", "val": 2}, "high"],
                },
                [0.1, 0.3, 0.6],
            ),
        ]
        for raw_q, probs in cases:
            q_mlx = mlx_format.normalize_question(raw_q)
            q_up = self.up_runtime.normalize_question(raw_q)
            self.assertEqual(q_mlx.kind, q_up.kind)
            self.assertEqual(q_mlx.rendered, q_up.rendered)
            self.assertEqual(q_mlx.keys, q_up.keys)
            ans_mlx = mlx_format.product_answer(q_mlx, probs)
            ans_up = self.up_runtime.product_answer(q_up, probs)
            self.assertEqual(ans_mlx, ans_up)

    def test_reversed_and_average_orders_parity(self) -> None:
        raw_q = {
            "type": "choice",
            "instructions": "Pick tool",
            "criteria": {"t1": "One", "t2": "Two", "t3": "Three"},
        }
        q_mlx = mlx_format.normalize_question(raw_q)
        q_up = self.up_runtime.normalize_question(raw_q)
        self.assertEqual(
            mlx_format.reversed_question(q_mlx),
            self.up_runtime.reversed_question(q_up),
        )
        fwd = [0.6, 0.3, 0.1]
        bwd = [0.2, 0.3, 0.5]
        self.assertEqual(
            mlx_format.average_orders(fwd, bwd),
            self.up_runtime.average_orders(fwd, bwd),
        )


class TestContractValidationAndNormalization(unittest.TestCase):
    def test_normalized_scales_and_validates(self) -> None:
        shares = mlx_format.normalized([2.0, 6.0, 2.0], 3)
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertAlmostEqual(shares[0], 0.2)
        self.assertAlmostEqual(shares[1], 0.6)
        self.assertAlmostEqual(shares[2], 0.2)

        with self.assertRaises(ValueError):
            mlx_format.normalized([0.5, 0.5], 3)
        with self.assertRaises(ValueError):
            mlx_format.normalized([0.0, 0.0], 2)
        with self.assertRaises(ValueError):
            mlx_format.normalized([-0.1, 1.1], 2)
        with self.assertRaises(ValueError):
            mlx_format.normalized([math.nan, 1.0], 2)
        with self.assertRaises(ValueError):
            mlx_format.normalized([math.inf, 1.0], 2)

    def test_score_expected_value_and_confidence(self) -> None:
        q = mlx_format.normalize_question(
            {
                "type": "score",
                "instructions": "Quality?",
                "criteria": ["bad", "ok", "good", "great", "perfect"],
            }
        )
        ans = mlx_format.product_answer(q, [0.0, 0.0, 0.0, 0.0, 5.0])
        self.assertEqual(ans["type"], "score")
        self.assertAlmostEqual(ans["score"], 4.0)
        self.assertAlmostEqual(ans["confidence"], 1.0)
        self.assertEqual(
            ans["legend"],
            {"0": "bad", "1": "ok", "2": "good", "3": "great", "4": "perfect"},
        )

        # Uniform distribution has confidence 0.0 and expected score 2.0
        uniform_ans = mlx_format.product_answer(q, [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(uniform_ans["score"], 2.0)
        self.assertAlmostEqual(uniform_ans["confidence"], 0.0)

    def test_invalid_questions_rejected(self) -> None:
        invalid_cases = [
            "not a dict",
            {"type": "unknown"},
            {"type": "choice", "criteria": {}},
            {"type": "choice", "criteria": {"": "empty key"}},
            {"type": "choice", "criteria": {f"k{i}": None for i in range(256)}},
            {"type": "noul", "criteria": {"maybe": "bad"}},
            {"type": "score", "criteria": ["only one"]},
            {"type": "score", "criteria": [f"lvl{i}" for i in range(11)]},
            {"type": "score", "criteria": ["dup", "dup"]},
            {"type": "score", "criteria": ["valid", ""]},
            {"type": "noul", "instructions": float("nan")},
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError):
                mlx_format.normalize_question(bad)


class TestQuantizeAndTemperatureValidation(unittest.TestCase):
    def test_normalize_quantize_bits_valid(self) -> None:
        self.assertIsNone(_quant.normalize_quantize_bits(None))
        self.assertIsNone(_quant.normalize_quantize_bits("none"))
        self.assertIsNone(_quant.normalize_quantize_bits(" NONE "))
        self.assertEqual(_quant.normalize_quantize_bits(4), 4)
        self.assertEqual(_quant.normalize_quantize_bits("4"), 4)
        self.assertEqual(_quant.normalize_quantize_bits(8), 8)
        self.assertEqual(_quant.normalize_quantize_bits("8"), 8)
        self.assertEqual(_quant.normalize_quantize_bits("mixed"), "mixed")
        self.assertEqual(_quant.normalize_quantize_bits("MIXED"), "mixed")
        self.assertEqual(_quant.normalize_quantize_bits(" 4+8 "), "mixed")
        self.assertNotIn("mlx.core", sys.modules)

    def test_normalize_quantize_bits_invalid(self) -> None:
        invalid = [True, False, 0, 2, 16, 4.0, "", "fp16", "3+4", "eight"]
        for bad in invalid:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                _quant.normalize_quantize_bits(bad)

    def test_resolve_temperature_validation(self) -> None:
        self.assertEqual(_quant.resolve_temperature(None, {"temperature": 1.25}), 1.25)
        self.assertEqual(_quant.resolve_temperature(None, {}), 1.0)
        self.assertEqual(_quant.resolve_temperature(0.75, {"temperature": 1.25}), 0.75)
        for bad in (0, 0.0, -0.5, float("nan"), float("inf"), True, "bad"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                _quant.resolve_temperature(bad, {"temperature": 1.0})

    def test_tail_layer_prefixes(self) -> None:
        self.assertEqual(
            _quant.tail_layer_prefixes(12, 3),
            ("layers.9.", "layers.10.", "layers.11."),
        )
        self.assertEqual(
            _quant.tail_layer_prefixes(2, 3),
            ("layers.0.", "layers.1."),
        )
        self.assertEqual(_quant.tail_layer_prefixes(0, 3), ())
        with self.assertRaises(ValueError):
            _quant.tail_layer_prefixes(-1, 3)


if __name__ == "__main__":
    unittest.main()
