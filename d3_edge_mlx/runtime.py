"""Pure MLX System One runtime for d3-edge checkpoints."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
from transformers import AutoTokenizer

from ._quant import normalize_quantize_bits, resolve_temperature

from .format import (
    MAX_OPTIONS,
    SYSTEM_PROMPT,
    Question,
    _json_value,
    answer_codes,
    average_orders,
    normalize_question,
    product_answer,
    render,
    reversed_question,
    user_prompt,
)
from .model import D3TextBackbone, load_d3_backbone
from .vision import D3VisionTower, load_d3_vision, preprocess_images

FORMAT_VERSION = 1
DEFAULT_BATCH_SIZE = 8
MERGE_TOKENS = 8192


@dataclass
class Prepared:
    """A validated and tokenized System One request."""

    keys: list[str]
    questions: dict[str, Question] = field(default_factory=dict)
    sequences: dict[str, list[int]] = field(default_factory=dict)
    reversed_sequences: dict[str, list[int]] = field(default_factory=dict)
    errors: dict[str, dict[str, Any]] = field(default_factory=dict)
    image_features: Optional[mx.array] = None

    @property
    def runnable(self) -> list[str]:
        return [k for k in self.keys if k in self.sequences]


class D3EdgeMLX:
    """Loaded MLX d3-edge code-readout runtime for System One typed decisions."""

    def __init__(
        self,
        root: Path,
        *,
        backbone: D3TextBackbone,
        readout_weight: mx.array,
        tokenizer: Any,
        config: dict[str, Any],
        decision_config: dict[str, Any],
        vision_tower: Optional[D3VisionTower] = None,
        quantize_bits: Optional[int | str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        permutation_average: bool = False,
        max_length: Optional[int] = None,
        model_name: Optional[str] = None,
        loaded_seconds: float = 0.0,
        temperature: Optional[float] = None,
    ):
        self.root = Path(root)
        self.backbone = backbone
        self.readout_weight = readout_weight
        self.vision_tower = vision_tower
        self.modalities = ["text", "image"] if vision_tower is not None else ["text"]
        self.image_token_id = int(config.get("image_token_id", 248056))
        self.preprocessor_config: dict[str, Any] = {}
        pp_path = self.root / "preprocessor_config.json"
        if pp_path.is_file():
            self.preprocessor_config = json.loads(pp_path.read_text(encoding="utf-8"))
        self.tokenizer = tokenizer
        self.config = config
        self.decision_config = decision_config
        self.quantize_bits = normalize_quantize_bits(quantize_bits)
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        self.permutation_average = bool(permutation_average)

        if decision_config.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"decision_config.json format_version {decision_config.get('format_version')!r} != {FORMAT_VERSION}"
            )
        if decision_config.get("prompt", "d3") != "d3":
            raise ValueError(
                f"Unsupported prompt family: {decision_config.get('prompt')!r}"
            )
        if decision_config.get("pooling", "last") != "last":
            raise ValueError(
                f"Unsupported pooling: {decision_config.get('pooling')!r}"
            )

        self.temperature = resolve_temperature(temperature, decision_config)

        limit = decision_config.get("max_length") if max_length is None else max_length
        self.max_length = int(limit) if limit else None
        self.model_name = model_name or self.root.name
        self.loaded_seconds = loaded_seconds

        self.tokenizer.padding_side = "left"
        codes, token_ids = answer_codes(self.tokenizer)
        if (
            decision_config.get("codes") != codes
            or decision_config.get("token_ids") != token_ids
        ):
            raise ValueError(
                "answer codes or token ids in decision_config.json differ from tokenizer output"
            )
        self.codes = codes
        self.token_ids = token_ids

        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("tokenizer has no pad_token_id")

        hidden_size = backbone.args.hidden_size
        if tuple(readout_weight.shape) != (MAX_OPTIONS, hidden_size):
            raise ValueError(
                f"readout_weight has shape {tuple(readout_weight.shape)}, expected {(MAX_OPTIONS, hidden_size)}"
            )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | os.PathLike,
        *,
        quantize_bits: Optional[int | str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        permutation_average: bool = False,
        max_length: Optional[int] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> D3EdgeMLX:
        """Load a local d3-edge checkpoint into pure MLX (BF16, 8-bit, 4-bit, or mixed 4+8-bit)."""
        normalized_bits = normalize_quantize_bits(quantize_bits)
        if temperature is not None:
            resolve_temperature(temperature)

        started = time.perf_counter()
        root = Path(os.fspath(model_dir)).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {root}")

        backbone, readout_weight, config, decision_config = load_d3_backbone(
            root, quantize_bits=normalized_bits
        )
        vision_tower = load_d3_vision(root, config, quantize_bits=normalized_bits)
        tokenizer = AutoTokenizer.from_pretrained(str(root))
        loaded_seconds = time.perf_counter() - started

        return cls(
            root,
            backbone=backbone,
            readout_weight=readout_weight,
            tokenizer=tokenizer,
            config=config,
            decision_config=decision_config,
            vision_tower=vision_tower,
            quantize_bits=normalized_bits,
            batch_size=batch_size,
            permutation_average=permutation_average,
            max_length=max_length,
            model_name=model_name,
            loaded_seconds=loaded_seconds,
            temperature=temperature,
        )

    def _render_text(
        self, state: Any, question: Mapping[str, Any], n_images: int = 0
    ) -> str:
        if n_images < 1:
            return render(self.tokenizer, state, question, self.codes)
        media: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
        text_item = {"type": "text", "text": user_prompt(state, question, self.codes)}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": media + [text_item]},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _encode_images(
        self, images: Sequence[Any]
    ) -> tuple[mx.array, list[int]]:
        if self.vision_tower is None:
            raise ValueError(
                f"Vision tower is disabled for quantize_bits={self.quantize_bits!r}; "
                "use quantize_bits=8 or None (BF16) for image inputs."
            )
        pp = self.preprocessor_config
        patch_size = int(pp.get("patch_size", self.vision_tower.patch_size))
        temporal_patch_size = int(
            pp.get("temporal_patch_size", self.vision_tower.temporal_patch_size)
        )
        merge_size = int(pp.get("merge_size", self.vision_tower.spatial_merge_size))
        image_mean = pp.get("image_mean", (0.5, 0.5, 0.5))
        image_std = pp.get("image_std", (0.5, 0.5, 0.5))
        patches, grids = preprocess_images(
            images,
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            merge_size=merge_size,
            image_mean=image_mean,
            image_std=image_std,
        )
        features = self.vision_tower(patches, grids)
        mx.eval(features)
        merge_unit = merge_size * merge_size
        token_counts = [(t * h * w) // merge_unit for t, h, w in grids]
        return features, token_counts

    def _expand_image_tokens(
        self, sequence: list[int], token_counts: Sequence[int]
    ) -> list[int]:
        if not token_counts:
            return sequence
        expanded: list[int] = []
        img_idx = 0
        for tok in sequence:
            if tok == self.image_token_id and img_idx < len(token_counts):
                expanded.extend([self.image_token_id] * token_counts[img_idx])
                img_idx += 1
            else:
                expanded.append(tok)
        if img_idx != len(token_counts):
            raise ValueError(
                f"Expected {len(token_counts)} image placeholder tokens, found {img_idx}"
            )
        return expanded

    def prepare(
        self,
        state: Any,
        questions: Mapping[str, Any],
        images: Optional[Sequence[Any]] = None,
    ) -> Prepared:
        """Validate, render, and tokenize every question in request order."""
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError(
                "questions must be a nonempty mapping of question IDs to questions"
            )
        if any(not isinstance(key, str) or not key for key in questions):
            raise ValueError("question IDs must be nonempty strings")
        _json_value(state)

        image_list = list(images) if images else []
        if images is not None and not isinstance(images, (list, tuple)):
            raise ValueError("images must be a list of image paths, URLs, or PIL images")
        image_features: Optional[mx.array] = None
        token_counts: list[int] = []
        if image_list:
            image_features, token_counts = self._encode_images(image_list)

        prepared = Prepared(keys=list(questions), image_features=image_features)
        texts: list[tuple[str, str]] = []
        for key, question in questions.items():
            try:
                normalized_q = normalize_question(question)
                prompt_text = self._render_text(
                    state, normalized_q.rendered, n_images=len(image_list)
                )
            except ValueError as exc:
                kind = question.get("type") if isinstance(question, Mapping) else None
                prepared.errors[key] = {
                    "type": kind,
                    "error": "invalid_question",
                    "message": str(exc),
                }
                continue
            prepared.questions[key] = normalized_q
            texts.append((key, prompt_text))

        if texts:
            encoded = self.tokenizer(
                [text for _, text in texts],
                add_special_tokens=False,
            )["input_ids"]
            for (key, _), sequence in zip(texts, encoded):
                if token_counts:
                    sequence = self._expand_image_tokens(sequence, token_counts)
                if self.max_length is not None and len(sequence) > self.max_length:
                    prepared.errors[key] = {
                        "type": prepared.questions[key].kind,
                        "error": "max_length_exceeded",
                        "message": (
                            f"the question prompt has {len(sequence)} tokens, over the maximum "
                            f"context length of {self.max_length} tokens; nothing was truncated"
                        ),
                    }
                    continue
                prepared.sequences[key] = sequence

        if self.permutation_average:
            self._prepare_reversed(state, prepared, token_counts=token_counts)

        return prepared

    def _prepare_reversed(
        self,
        state: Any,
        prepared: Prepared,
        *,
        token_counts: Sequence[int] = (),
    ) -> None:
        texts: list[tuple[str, str]] = []
        for key in prepared.runnable:
            flipped = reversed_question(prepared.questions[key])
            if flipped is not None:
                texts.append(
                    (key, self._render_text(state, flipped, n_images=len(token_counts)))
                )
        if not texts:
            return

        encoded = self.tokenizer(
            [text for _, text in texts],
            add_special_tokens=False,
        )["input_ids"]
        for (key, _), sequence in zip(texts, encoded):
            if token_counts:
                sequence = self._expand_image_tokens(sequence, token_counts)
            if self.max_length is not None and len(sequence) > self.max_length:
                prepared.sequences.pop(key, None)
                prepared.errors[key] = {
                    "type": prepared.questions[key].kind,
                    "error": "max_length_exceeded",
                    "message": (
                        f"the reversed-option prompt has {len(sequence)} tokens, over the maximum "
                        f"context length of {self.max_length} tokens; nothing was truncated"
                    ),
                }
            else:
                prepared.reversed_sequences[key] = sequence

    def _inject_image_features(
        self,
        padded_ids: Sequence[Sequence[int]],
        input_ids: mx.array,
        image_features: mx.array,
    ) -> mx.array:
        embeds = self.backbone.embed_tokens(input_ids)
        feats = image_features.astype(embeds.dtype)
        num_feats = feats.shape[0]
        rows: list[mx.array] = []
        for row_idx, seq in enumerate(padded_ids):
            positions = [i for i, tok in enumerate(seq) if tok == self.image_token_id]
            if len(positions) != num_feats:
                raise ValueError(
                    f"Row {row_idx} has {len(positions)} image slots but {num_feats} visual tokens"
                )
            if not positions:
                rows.append(embeds[row_idx : row_idx + 1])
                continue
            start, end = positions[0], positions[-1] + 1
            if end - start == num_feats:
                prefix = embeds[row_idx : row_idx + 1, :start, :]
                suffix = embeds[row_idx : row_idx + 1, end:, :]
                rows.append(mx.concatenate([prefix, feats[None, :, :], suffix], axis=1))
            else:
                parts: list[mx.array] = []
                cursor = 0
                feat_idx = 0
                for pos in positions:
                    if pos > cursor:
                        parts.append(embeds[row_idx : row_idx + 1, cursor:pos, :])
                    parts.append(feats[None, feat_idx : feat_idx + 1, :])
                    feat_idx += 1
                    cursor = pos + 1
                if cursor < len(seq):
                    parts.append(embeds[row_idx : row_idx + 1, cursor:, :])
                rows.append(mx.concatenate(parts, axis=1))
        return mx.concatenate(rows, axis=0)

    def logits(
        self,
        sequences: Sequence[Sequence[int]],
        counts: Sequence[int],
        image_features: Optional[mx.array] = None,
    ) -> mx.array:
        """Compute masked FP32 code logits ``[B, 255]`` for one left-padded batch."""
        if not sequences:
            raise ValueError("sequences must be non-empty")
        width = max(len(s) for s in sequences)
        has_padding = any(len(s) != width for s in sequences)

        padded_ids = [
            [self.pad_id] * (width - len(seq)) + list(seq) for seq in sequences
        ]
        input_ids = mx.array(padded_ids, dtype=mx.int32)

        if has_padding:
            mask_rows = [
                [False] * (width - len(seq)) + [True] * len(seq) for seq in sequences
            ]
            attention_mask: Optional[mx.array] = mx.array(mask_rows, dtype=mx.bool_)
        else:
            attention_mask = None

        if image_features is not None:
            inputs_embeds = self._inject_image_features(
                padded_ids, input_ids, image_features
            )
            raw_logits = self.backbone(
                attention_mask=attention_mask,
                readout_weight=self.readout_weight,
                inputs_embeds=inputs_embeds,
            )
        else:
            raw_logits = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                readout_weight=self.readout_weight,
            )

        limit = mx.array(list(counts), dtype=mx.int32)[:, None]
        invalid = mx.arange(MAX_OPTIONS, dtype=mx.int32)[None, :] >= limit
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        return mx.where(invalid, neg_inf, raw_logits)

    def probabilities(
        self,
        sequences: Sequence[Sequence[int]],
        counts: Sequence[int],
        image_features: Optional[mx.array] = None,
    ) -> list[list[float]]:
        """Option probabilities per question in FP32, sliced to each question's option count."""
        masked_logits = self.logits(
            sequences, counts, image_features=image_features
        )
        probs = mx.softmax(masked_logits / self.temperature, axis=-1)
        mx.eval(probs)
        rows = probs.tolist()
        return [row[:count] for row, count in zip(rows, counts)]

    def run(self, prepared: Prepared) -> tuple[dict[str, list[float]], int]:
        """Run all runnable questions in batches and return ``(probabilities, input_tokens)``."""
        keys = prepared.runnable
        out: dict[str, list[float]] = {}
        for start in range(0, len(keys), self.batch_size):
            chunk = keys[start : start + self.batch_size]
            extra = [k for k in chunk if k in prepared.reversed_sequences]
            sequences = [prepared.sequences[k] for k in chunk] + [
                prepared.reversed_sequences[k] for k in extra
            ]
            counts = [len(prepared.questions[k].keys) for k in chunk + extra]
            n = len(chunk)
            if extra and len(sequences) * max(map(len, sequences)) > MERGE_TOKENS:
                probs = self.probabilities(
                    sequences[:n], counts[:n], image_features=prepared.image_features
                ) + self.probabilities(
                    sequences[n:], counts[n:], image_features=prepared.image_features
                )
            else:
                probs = self.probabilities(
                    sequences, counts, image_features=prepared.image_features
                )
            out.update(zip(chunk, probs))
            for key, backward in zip(extra, probs[n:]):
                out[key] = average_orders(out[key], backward)

        total_tokens = sum(len(prepared.sequences[k]) for k in keys) + sum(
            len(s) for s in prepared.reversed_sequences.values()
        )
        return out, total_tokens

    def respond(
        self,
        prepared: Prepared,
        probabilities: Mapping[str, Sequence[float]],
        tokens: int,
    ) -> dict[str, Any]:
        """Format final System One response dict matching upstream ``d3_runtime``."""
        answers: dict[str, Any] = {}
        for key in prepared.keys:
            if key in prepared.errors:
                answers[key] = prepared.errors[key]
                continue
            question = prepared.questions[key]
            try:
                answers[key] = product_answer(question, probabilities[key])
            except ValueError as exc:
                answers[key] = {
                    "type": question.kind,
                    "error": "invalid_model_output",
                    "message": str(exc),
                }
        return {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }

    def system_one(
        self,
        state: Any = None,
        questions: Optional[Mapping[str, Any]] = None,
        images: Optional[Sequence[Any]] = None,
    ) -> dict[str, Any]:
        """Run System One typed decisions (choice / noul / score) on a shared state."""
        if questions is None:
            raise ValueError(
                "questions must be a nonempty mapping of question IDs to questions"
            )
        prepared = self.prepare(state, questions, images=images)
        probabilities, tokens = self.run(prepared)
        return self.respond(prepared, probabilities, tokens)

    def warmup(self) -> float:
        """Warm up MLX graph compilation with single and padded batched prompts."""
        started = time.perf_counter()
        sample_q = {"warm": {"type": "noul", "instructions": "Warm-up check."}}
        self.system_one(state="warm-up", questions=sample_q)
        if self.batch_size > 1:
            self.probabilities(
                [
                    [self.token_ids[i % len(self.token_ids)] for i in range(16)],
                    [self.token_ids[i % len(self.token_ids)] for i in range(24)],
                ],
                [2, 2],
            )
        return time.perf_counter() - started


def load(
    model_dir: str | os.PathLike,
    *,
    quantize_bits: Optional[int | str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    permutation_average: bool = False,
    max_length: Optional[int] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
) -> D3EdgeMLX:
    """Load a ``D3EdgeMLX`` runtime from ``model_dir``."""
    return D3EdgeMLX.from_pretrained(
        model_dir,
        quantize_bits=quantize_bits,
        batch_size=batch_size,
        permutation_average=permutation_average,
        max_length=max_length,
        model_name=model_name,
        temperature=temperature,
    )
