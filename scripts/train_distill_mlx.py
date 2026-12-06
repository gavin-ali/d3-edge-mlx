#!/usr/bin/env python3
"""Train tail-3-layer LoRA + FP32 readout distillation for d3-edge in pure MLX.

Freezes the entire D3TextBackbone except LoRA adapters on the final 3 full-attention
layers (layers[-3:]) and the FP32 readout head (with L2 anchor regularization),
optimizes KL(teacher_probs || student_probs) with AdamW + gradient accumulation,
and merges/exports a standard d3-edge checkpoint directory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from safetensors import safe_open
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from d3_edge_mlx._quant import resolve_temperature
from d3_edge_mlx.format import answer_codes, normalize_question, normalized, render
from d3_edge_mlx.model import D3TextBackbone, load_d3_backbone

DEFAULT_MODEL_DIR = Path.home() / "models" / "d3-edge"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "distill_dataset_220.json"
DEFAULT_OUT_DIR = Path.home() / "models" / "d3-edge-distilled-v1"

LORA_TARGETS: tuple[tuple[str, str], ...] = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper over a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base = base
        self.base.freeze(recurse=True)

        out_dims, in_dims = base.weight.shape
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_a = mx.random.normal(
            shape=(self.rank, in_dims), dtype=mx.float32
        ) * (1.0 / math.sqrt(in_dims))
        self.lora_b = mx.zeros((out_dims, self.rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        lora_out = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
        return base_out + (self.scale * lora_out).astype(base_out.dtype)

    def merged_weight(self) -> mx.array:
        """Return lossless BF16-merged weight ``(W_bf16.fp32 + scale * (B @ A)).bf16``."""
        delta = self.scale * (self.lora_b @ self.lora_a)
        return (self.base.weight.astype(mx.float32) + delta).astype(
            self.base.weight.dtype
        )


class DistillModel(nn.Module):
    """Training wrapper holding D3TextBackbone (tail LoRA) and FP32 readout_weight."""

    def __init__(self, backbone: D3TextBackbone, readout_weight: mx.array):
        super().__init__()
        self.backbone = backbone
        self.readout_weight = readout_weight.astype(mx.float32)

    def encode_prefix(self, input_ids: mx.array, tail_count: int = 3) -> mx.array:
        """Run frozen embedding + prefix layers ``[:-tail_count]`` (no padding)."""
        hidden = self.backbone.embed_tokens(input_ids)
        prefix_layers = self.backbone.layers[:-tail_count]
        for layer in prefix_layers:
            hidden = layer(hidden, mask=None, cache=None)
        return mx.stop_gradient(hidden)

    def forward_tail_logits(
        self,
        prefix_hidden: mx.array,
        num_options: int,
        temperature: float = 1.0,
        tail_count: int = 3,
    ) -> mx.array:
        """Run trainable tail layers ``[-tail_count:]``, final RMSNorm, and slice readout logits."""
        hidden = prefix_hidden
        for layer in self.backbone.layers[-tail_count:]:
            hidden = layer(hidden, mask=None, cache=None)
        hidden = self.backbone.norm(hidden)
        last_hidden = hidden[0, -1, :].astype(mx.float32)
        logits = last_hidden @ self.readout_weight[:num_options].T
        if temperature != 1.0:
            logits = logits / temperature
        return logits


@dataclass
class PreparedSample:
    """Pre-rendered, tokenized, and validated distillation sample."""

    sample_id: str
    split: str
    category: str
    input_ids: list[int]
    teacher_probs: list[float]
    teacher_neg_ent: float
    teacher_argmax: int
    num_options: int
    prefix_hidden: Optional[mx.array] = None


def attach_tail_lora(
    distill_model: DistillModel,
    *,
    rank: int,
    alpha: float,
    tail_count: int = 3,
) -> dict[str, LoRALinear]:
    """Freeze all parameters, wrap ``layers[-tail_count:]`` linears with LoRA, and unfreeze adapters + readout."""
    distill_model.freeze(recurse=True)

    backbone = distill_model.backbone
    num_layers = len(backbone.layers)
    if num_layers < tail_count:
        raise ValueError(f"Model has {num_layers} layers < tail_count {tail_count}")

    lora_modules: dict[str, LoRALinear] = {}
    start_idx = num_layers - tail_count
    for layer_idx in range(start_idx, num_layers):
        layer = backbone.layers[layer_idx]
        if layer.is_linear:
            raise ValueError(
                f"Expected full_attention at tail layer {layer_idx}, got linear_attention"
            )
        for parent_name, proj_name in LORA_TARGETS:
            parent = getattr(layer, parent_name)
            base_linear = getattr(parent, proj_name)
            if not isinstance(base_linear, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at layers.{layer_idx}.{parent_name}.{proj_name}, got {type(base_linear)}"
                )
            lora_mod = LoRALinear(base_linear, rank=rank, alpha=alpha)
            setattr(parent, proj_name, lora_mod)
            lora_mod.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            key = f"layers.{layer_idx}.{parent_name}.{proj_name}.weight"
            lora_modules[key] = lora_mod

    distill_model.unfreeze(keys=["readout_weight"], recurse=False)
    return lora_modules


def load_and_prepare_samples(
    dataset_path: Path,
    tokenizer: Any,
    codes: list[str],
    max_length: Optional[int],
) -> tuple[list[PreparedSample], list[PreparedSample]]:
    """Pre-render and tokenize train/val samples using ``d3_edge_mlx.format``."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    records = raw.get("records", raw) if isinstance(raw, dict) else raw
    if not isinstance(records, list) or not records:
        raise ValueError(f"No records found in dataset {dataset_path}")

    train_samples: list[PreparedSample] = []
    val_samples: list[PreparedSample] = []

    for rec in records:
        qid = rec["id"]
        split = rec["split"]
        category = rec.get("category", "unknown")
        nq = normalize_question(rec["question"])
        num_options = len(nq.keys)
        probs = normalized(rec["teacher_probs"], num_options)

        prompt_text = render(tokenizer, rec["state"], nq.rendered, codes)
        input_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if max_length is not None and len(input_ids) > max_length:
            raise ValueError(
                f"Sample {qid} prompt length {len(input_ids)} exceeds max_length={max_length}"
            )

        neg_ent = sum(p * math.log(p) for p in probs if p > 0.0)
        teacher_argmax = max(range(num_options), key=lambda i: probs[i])
        prepared = PreparedSample(
            sample_id=qid,
            split=split,
            category=category,
            input_ids=input_ids,
            teacher_probs=probs,
            teacher_neg_ent=neg_ent,
            teacher_argmax=teacher_argmax,
            num_options=num_options,
        )
        if split == "train":
            train_samples.append(prepared)
        elif split == "val":
            val_samples.append(prepared)
        else:
            raise ValueError(f"Unexpected split {split!r} for sample {qid}")

    if not train_samples or not val_samples:
        raise ValueError(
            f"Need non-empty train and val splits, got train={len(train_samples)}, val={len(val_samples)}"
        )
    return train_samples, val_samples


def cache_prefix_activations(
    distill_model: DistillModel,
    samples: list[PreparedSample],
    tail_count: int = 3,
) -> None:
    """Compute and cache frozen prefix hidden states once to accelerate multi-epoch training."""
    t0 = time.perf_counter()
    for idx, sample in enumerate(samples, 1):
        ids_arr = mx.array([sample.input_ids], dtype=mx.int32)
        h_prefix = distill_model.encode_prefix(ids_arr, tail_count=tail_count)
        mx.eval(h_prefix)
        sample.prefix_hidden = h_prefix
        if idx % 50 == 0 or idx == len(samples):
            print(f"  [cache] {idx}/{len(samples)} prefix activations cached", flush=True)
    dt = time.perf_counter() - t0
    print(f"  [cache] Finished caching {len(samples)} samples in {dt:.2f}s", flush=True)


def evaluate_validation(
    distill_model: DistillModel,
    val_samples: list[PreparedSample],
    *,
    temperature: float,
    tail_count: int = 3,
) -> dict[str, Any]:
    """Evaluate argmax agreement rate and mean KL divergence on the validation split."""
    total_kl = 0.0
    agreements = 0

    for sample in val_samples:
        if sample.prefix_hidden is not None:
            prefix_h = sample.prefix_hidden
        else:
            ids_arr = mx.array([sample.input_ids], dtype=mx.int32)
            prefix_h = distill_model.encode_prefix(ids_arr, tail_count=tail_count)

        logits = distill_model.forward_tail_logits(
            prefix_h,
            sample.num_options,
            temperature=temperature,
            tail_count=tail_count,
        )
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        teacher_t = mx.array(sample.teacher_probs, dtype=mx.float32)
        kl = -mx.sum(teacher_t * log_probs) + sample.teacher_neg_ent
        pred_idx = mx.argmax(logits, axis=-1)
        mx.eval(kl, pred_idx)

        total_kl += float(kl.item())
        if int(pred_idx.item()) == sample.teacher_argmax:
            agreements += 1

    n = len(val_samples)
    return {
        "val_kl": total_kl / n,
        "val_agreement": agreements / n,
        "val_agreements": agreements,
        "val_total": n,
    }


def clone_trainable_state(distill_model: DistillModel) -> dict[str, Any]:
    """Snapshot current trainable parameters as detached evaluated arrays."""
    snapshot = tree_map(lambda x: mx.array(x), distill_model.trainable_parameters())
    mx.eval(snapshot)
    return snapshot


def export_distilled_checkpoint(
    *,
    model_dir: Path,
    out_dir: Path,
    lora_modules: dict[str, LoRALinear],
    readout_weight: mx.array,
) -> None:
    """Merge tail LoRA weights into BF16 shards and write a standard d3-edge checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute merged BF16 projections for layers[-3:]
    merged_overrides: dict[str, mx.array] = {}
    for canonical_key, lora_mod in lora_modules.items():
        merged_overrides[canonical_key] = lora_mod.merged_weight()
    mx.eval(merged_overrides)

    # 2. Copy original model*.safetensors and overwrite ONLY the merged layers[-3:] projection keys
    shard_paths = sorted(model_dir.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model*.safetensors found in {model_dir}")

    replaced_keys: set[str] = set()
    for shard_path in shard_paths:
        with safe_open(str(shard_path), framework="numpy") as f:
            metadata = f.metadata()
        raw_weights = mx.load(str(shard_path))
        if not isinstance(raw_weights, dict):
            raise ValueError(f"Expected dict in {shard_path}")

        for orig_key in list(raw_weights.keys()):
            canonical = orig_key
            if canonical.startswith("model.language_model."):
                canonical = canonical.removeprefix("model.language_model.")
            elif canonical.startswith("language_model."):
                canonical = canonical.removeprefix("language_model.")

            if canonical in merged_overrides:
                override = merged_overrides[canonical]
                orig_tensor = raw_weights[orig_key]
                if tuple(override.shape) != tuple(orig_tensor.shape):
                    raise ValueError(
                        f"Shape mismatch for {orig_key}: merged {tuple(override.shape)} vs orig {tuple(orig_tensor.shape)}"
                    )
                raw_weights[orig_key] = override.astype(orig_tensor.dtype)
                replaced_keys.add(canonical)

        out_shard = out_dir / shard_path.name
        mx.save_safetensors(str(out_shard), raw_weights, metadata=metadata)

    missing_keys = set(merged_overrides.keys()) - replaced_keys
    if missing_keys:
        raise RuntimeError(
            f"Merged LoRA keys were not found in original safetensors shards: {sorted(missing_keys)}"
        )

    # 3. Save FP32 readout.safetensors
    readout_fp32 = readout_weight.astype(mx.float32)
    mx.eval(readout_fp32)
    mx.save_safetensors(str(out_dir / "readout.safetensors"), {"weight": readout_fp32})

    # 4. Copy config, decision_config, tokenizer, and auxiliary checkpoint files
    for src_file in sorted(model_dir.iterdir()):
        if not src_file.is_file():
            continue
        if src_file.name.endswith(".safetensors"):
            continue
        if src_file.name.startswith("."):
            continue
        shutil.copy2(src_file, out_dir / src_file.name)


def verify_exported_checkpoint(
    *,
    distill_model: DistillModel,
    out_dir: Path,
    sample: PreparedSample,
    temperature: float,
) -> float:
    """Reload the exported checkpoint via ``load_d3_backbone`` and verify numerical match."""
    ids_arr = mx.array([sample.input_ids], dtype=mx.int32)
    if sample.prefix_hidden is not None:
        ref_logits = distill_model.forward_tail_logits(
            sample.prefix_hidden,
            sample.num_options,
            temperature=temperature,
        )
    else:
        prefix_h = distill_model.encode_prefix(ids_arr)
        ref_logits = distill_model.forward_tail_logits(
            prefix_h,
            sample.num_options,
            temperature=temperature,
        )

    reloaded_backbone, reloaded_readout, _, _ = load_d3_backbone(
        out_dir, quantize_bits=None
    )
    reloaded_logits = reloaded_backbone(
        ids_arr, attention_mask=None, readout_weight=reloaded_readout
    )[0, : sample.num_options]
    if temperature != 1.0:
        reloaded_logits = reloaded_logits / temperature

    diff = mx.max(mx.abs(ref_logits - reloaded_logits))
    mx.eval(diff)
    return float(diff.item())


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill d3-edge on Apple Silicon GPU with tail-3-layer LoRA + FP32 readout."
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Base d3-edge checkpoint directory")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Soft-labeled distillation JSON path")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Export directory for merged distilled checkpoint")
    parser.add_argument("--log-out", default=None, help="Optional path for training log JSON (default: <out-dir>/distill_log.json)")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank (default: 8)")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (default: 16.0)")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="AdamW learning rate (default: 1.5e-4)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (default: 0.0)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs (default: 4)")
    parser.add_argument("--anchor-lambda", type=float, default=1e-2, help="L2 anchor regularization on readout_weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-cache-prefix", action="store_true", help="Disable caching frozen layers[:-3] activations")
    parser.add_argument("--skip-verify", action="store_true", help="Skip reload verification after export")
    args = parser.parse_args(argv)

    if args.grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")

    random.seed(args.seed)
    mx.random.seed(args.seed)

    model_dir = Path(args.model_dir).expanduser().resolve()
    dataset_path = Path(args.dataset).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    log_path = Path(args.log_out).expanduser().resolve() if args.log_out else (out_dir / "distill_log.json")

    print(f"Loading base d3-edge BF16 model from {model_dir} ...", flush=True)
    backbone, readout_weight, _config, decision_config = load_d3_backbone(
        model_dir, quantize_bits=None
    )
    temperature = resolve_temperature(None, decision_config)
    max_length = decision_config.get("max_length")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.padding_side = "left"
    codes, token_ids = answer_codes(tokenizer)
    if decision_config.get("codes") != codes or decision_config.get("token_ids") != token_ids:
        raise ValueError("Tokenizer answer codes/token_ids mismatch decision_config.json")

    distill_model = DistillModel(backbone, readout_weight)
    readout_init = mx.array(readout_weight, dtype=mx.float32)
    mx.eval(readout_init)

    lora_modules = attach_tail_lora(distill_model, rank=args.rank, alpha=args.alpha, tail_count=3)
    trainable_flat = tree_flatten(distill_model.trainable_parameters())
    trainable_param_count = sum(v.size for _, v in trainable_flat)
    print(
        f"Attached LoRA (rank={args.rank}, alpha={args.alpha}) to {len(lora_modules)} tail projections + FP32 readout_weight; "
        f"trainable tensors={len(trainable_flat)}, params={trainable_param_count:,}",
        flush=True,
    )

    train_samples, val_samples = load_and_prepare_samples(
        dataset_path, tokenizer, codes, max_length=max_length
    )
    print(
        f"Prepared dataset: train={len(train_samples)}, val={len(val_samples)} (temperature={temperature})",
        flush=True,
    )

    # Keep backbone in eval mode so frozen GatedDeltaNet uses fast Metal kernel when uncached;
    # tail layers[-3:] are full_attention without dropout.
    distill_model.eval()

    if not args.no_cache_prefix:
        print("Caching frozen prefix hidden states (layers[:-3]) ...", flush=True)
        cache_prefix_activations(distill_model, train_samples + val_samples, tail_count=3)

    # Step 0 baseline (LoRA B=0 => exact parity with base model)
    baseline_val = evaluate_validation(
        distill_model, val_samples, temperature=temperature, tail_count=3
    )
    print(
        f"[Step 0 Baseline] val_kl={baseline_val['val_kl']:.6f} | "
        f"val_agreement={baseline_val['val_agreements']}/{baseline_val['val_total']} "
        f"({baseline_val['val_agreement']*100:.2f}%)",
        flush=True,
    )

    best_val_kl = baseline_val["val_kl"]
    best_val_agreement = baseline_val["val_agreement"]
    best_epoch = 0
    best_state = clone_trainable_state(distill_model)

    optimizer = optim.AdamW(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        bias_correction=True,
    )
    optimizer.init(distill_model.trainable_parameters())

    def _scalar_loss(
        prefix_or_ids: mx.array,
        teacher_probs_arr: mx.array,
        teacher_neg_ent: float,
        num_options: int,
        use_cached_prefix: bool,
    ) -> mx.array:
        prefix_h = (
            prefix_or_ids
            if use_cached_prefix
            else distill_model.encode_prefix(prefix_or_ids, tail_count=3)
        )
        logits = distill_model.forward_tail_logits(
            prefix_h,
            num_options,
            temperature=temperature,
            tail_count=3,
        )
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        kl = -mx.sum(teacher_probs_arr * log_probs) + teacher_neg_ent
        anchor = args.anchor_lambda * mx.mean(
            (distill_model.readout_weight - readout_init) ** 2
        )
        return kl + anchor

    loss_and_grad_fn = nn.value_and_grad(distill_model, _scalar_loss)

    epoch_logs: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        order = list(train_samples)
        rng.shuffle(order)

        ep_total_loss = 0.0
        ep_kl_loss = 0.0
        accum_grads: Optional[dict[str, Any]] = None
        accum_count = 0
        opt_steps = 0

        for step_idx, sample in enumerate(order, 1):
            use_cached = sample.prefix_hidden is not None
            x_in = (
                sample.prefix_hidden
                if use_cached
                else mx.array([sample.input_ids], dtype=mx.int32)
            )
            teacher_t = mx.array(sample.teacher_probs, dtype=mx.float32)

            loss_val, grads = loss_and_grad_fn(
                x_in,
                teacher_t,
                sample.teacher_neg_ent,
                sample.num_options,
                use_cached,
            )
            anchor_val = args.anchor_lambda * mx.mean(
                (distill_model.readout_weight - readout_init) ** 2
            )
            kl_val = loss_val - anchor_val

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_count += 1
            mx.eval(loss_val, kl_val, accum_grads)

            ep_total_loss += float(loss_val.item())
            ep_kl_loss += float(kl_val.item())

            if accum_count == args.grad_accum or step_idx == len(order):
                scale = 1.0 / accum_count
                mean_grads = tree_map(lambda g: g * scale, accum_grads)
                optimizer.update(distill_model, mean_grads)
                mx.eval(distill_model.trainable_parameters(), optimizer.state)
                accum_grads = None
                accum_count = 0
                opt_steps += 1

        val_metrics = evaluate_validation(
            distill_model, val_samples, temperature=temperature, tail_count=3
        )
        ep_dt = time.perf_counter() - ep_t0
        train_loss_mean = ep_total_loss / len(order)
        train_kl_mean = ep_kl_loss / len(order)

        is_best = val_metrics["val_kl"] < best_val_kl
        if is_best:
            best_val_kl = val_metrics["val_kl"]
            best_val_agreement = val_metrics["val_agreement"]
            best_epoch = epoch
            best_state = clone_trainable_state(distill_model)

        epoch_record = {
            "epoch": epoch,
            "optimizer_steps": opt_steps,
            "train_total_loss": round(train_loss_mean, 6),
            "train_kl": round(train_kl_mean, 6),
            "val_kl": round(val_metrics["val_kl"], 6),
            "val_agreement": round(val_metrics["val_agreement"], 6),
            "val_agreements": val_metrics["val_agreements"],
            "val_total": val_metrics["val_total"],
            "elapsed_s": round(ep_dt, 2),
            "is_best": is_best,
        }
        epoch_logs.append(epoch_record)

        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"train_kl={train_kl_mean:.6f} train_loss={train_loss_mean:.6f} | "
            f"val_kl={val_metrics['val_kl']:.6f} "
            f"val_agreement={val_metrics['val_agreements']}/{val_metrics['val_total']} "
            f"({val_metrics['val_agreement']*100:.2f}%) | "
            f"{ep_dt:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    # Restore best parameters and export standard checkpoint
    distill_model.update(best_state)
    mx.eval(distill_model.trainable_parameters())

    print(
        f"Exporting best checkpoint (epoch={best_epoch}, val_kl={best_val_kl:.6f}, "
        f"val_agreement={best_val_agreement*100:.2f}%) to {out_dir} ...",
        flush=True,
    )
    export_distilled_checkpoint(
        model_dir=model_dir,
        out_dir=out_dir,
        lora_modules=lora_modules,
        readout_weight=distill_model.readout_weight,
    )

    max_export_diff: Optional[float] = None
    if not args.skip_verify:
        max_export_diff = verify_exported_checkpoint(
            distill_model=distill_model,
            out_dir=out_dir,
            sample=val_samples[0],
            temperature=temperature,
        )
        print(f"Export round-trip verification max|Δlogit|={max_export_diff:.6f}", flush=True)

    log_payload = {
        "config": {
            "model_dir": str(model_dir),
            "dataset": str(dataset_path),
            "out_dir": str(out_dir),
            "rank": args.rank,
            "alpha": args.alpha,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
            "anchor_lambda": args.anchor_lambda,
            "seed": args.seed,
            "temperature": temperature,
            "trainable_param_count": trainable_param_count,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
        },
        "baseline": {
            "epoch": 0,
            "val_kl": round(baseline_val["val_kl"], 6),
            "val_agreement": round(baseline_val["val_agreement"], 6),
            "val_agreements": baseline_val["val_agreements"],
            "val_total": baseline_val["val_total"],
        },
        "epochs": epoch_logs,
        "best": {
            "epoch": best_epoch,
            "val_kl": round(best_val_kl, 6),
            "val_agreement": round(best_val_agreement, 6),
        },
        "export_verify_max_abs_logit_diff": (
            round(max_export_diff, 6) if max_export_diff is not None else None
        ),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(log_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved training log to {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
