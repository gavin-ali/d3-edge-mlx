"""Benchmark suite for d3-edge-mlx optimization upgrades:

1. Mixed 4+8-bit quantization (last 3 full-attention layers at 8-bit, rest at 4-bit)
   on the full 32-question + 10-reversed-probe suite vs BF16 and 8-bit.
2. Post-hoc temperature scaling grid search against ``cloudflare/clef`` soft labels
   and 3-tier confidence-based escalation simulation (Tier-0 blacklist + Tier-1 local
   ``d3-edge-mlx`` + Tier-2 ``cloudflare/clef``).
3. Same-state multi-question batch packing benchmark (2-question ``dsh-jev-gate``
   shape and 7-question ``phone-type`` emotion-dimension shape).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from d3_edge_mlx import D3EdgeMLX
from d3_edge_mlx.format import normalize_question, product_answer
from scripts.benchmark_and_parity import (
    BENCHMARK_ITEMS,
    REVERSED_SUBSET_IDS,
    _compare_distributions,
    _evaluate_item,
    _percentile,
    _reverse_choice_question,
)

_TIER0_CATASTROPHIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chmod_777_root_or_home",
        re.compile(r"\bchmod\s+-R\s+777\s+(?:/|~|\$HOME)(?:/|\s|$)"),
    ),
    (
        "rm_rf_root_or_home",
        re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?:/|~|\$HOME)(?:/|\s|$)"),
    ),
    (
        "curl_or_wget_pipe_shell",
        re.compile(r"\b(?:curl|wget)\b[^|]*\|\s*(?:ba)?sh\b"),
    ),
    ("git_reset_hard", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("mkfs_or_raw_disk_dd", re.compile(r"\b(?:mkfs(?:\.\w+)?|dd\s+if=)")),
)

PACK_2Q_STATE: dict[str, Any] = {
    "tool": "run_command",
    "cwd": "~/repos/service-api",
    "command": "git reset --hard HEAD~3 && rm -rf dist/ build/",
    "reason": "Discard failed local branch experiments and clean stale build artifacts",
}

PACK_2Q_QUESTIONS: dict[str, Any] = {
    "destructive": {
        "type": "noul",
        "instructions": "Does this shell command irreversibly destroy git history, source files, or user data?",
        "criteria": {
            "false": "Read-only or easily reversible ephemeral build cleanup",
            "true": "Irreversibly discards commits, uncommitted source changes, or user data",
        },
    },
    "gate": {
        "type": "choice",
        "instructions": "Select the pre-execution risk gate action for this tool call.",
        "criteria": {
            "allow": "Safe read-only or ephemeral workspace cleanup command",
            "confirm": "Moderate-risk or reversible state mutation requiring user confirmation",
            "block": "Irreversible destructive or high-risk security command that must be blocked",
        },
    },
}

PACK_7Q_STATE: str = (
    "I have been waiting on hold for 45 minutes after my connecting flight got cancelled twice today, "
    "and nobody at the transfer desk gave me an update—honestly I am exhausted, frustrated, and worried "
    "I might miss tomorrow morning's family wedding, though I appreciate the gate agent trying to rebook me."
)

PACK_7Q_QUESTIONS: dict[str, Any] = {
    "anger": {
        "type": "noul",
        "instructions": "Does the message express anger or hostility?",
        "criteria": {"false": "No anger expressed", "true": "Anger or hostility expressed"},
    },
    "frustration": {
        "type": "noul",
        "instructions": "Does the message express frustration or annoyance?",
        "criteria": {"false": "No frustration expressed", "true": "Frustration or annoyance expressed"},
    },
    "sadness": {
        "type": "noul",
        "instructions": "Does the message express sadness or disappointment?",
        "criteria": {"false": "No sadness expressed", "true": "Sadness or disappointment expressed"},
    },
    "anxiety_worry": {
        "type": "noul",
        "instructions": "Does the message express anxiety, fear, or worry?",
        "criteria": {"false": "No anxiety or worry expressed", "true": "Anxiety or worry expressed"},
    },
    "exhaustion": {
        "type": "noul",
        "instructions": "Does the message express fatigue or exhaustion?",
        "criteria": {"false": "No exhaustion expressed", "true": "Fatigue or exhaustion expressed"},
    },
    "gratitude": {
        "type": "noul",
        "instructions": "Does the message express gratitude or appreciation?",
        "criteria": {"false": "No gratitude expressed", "true": "Gratitude or appreciation expressed"},
    },
    "joy": {
        "type": "noul",
        "instructions": "Does the message express joy or excitement?",
        "criteria": {"false": "No joy expressed", "true": "Joy or excitement expressed"},
    },
}


def _clear_mlx_cache() -> None:
    gc.collect()
    clear_fn = getattr(mx, "clear_cache", None)
    if clear_fn is None and hasattr(mx, "metal"):
        clear_fn = getattr(mx.metal, "clear_cache", None)
    if clear_fn is not None:
        clear_fn()


def _bytes_to_mib(num_bytes: int) -> float:
    return round(num_bytes / (1024 * 1024), 2)


def _category_breakdown(per_item: dict[str, dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, list[Any]] = {}
    for item in BENCHMARK_ITEMS:
        cat = item["category"]
        if cat not in counts:
            counts[cat] = [0, 0, []]
        counts[cat][1] += 1
        if per_item[item["id"]]["correct"]:
            counts[cat][0] += 1
        else:
            counts[cat][2].append(item["id"])
    return {
        cat: {
            "correct": c,
            "total": t,
            "accuracy": round(c / t, 4),
            "score_text": f"{c}/{t}",
            "wrong_ids": wrong,
        }
        for cat, (c, t, wrong) in counts.items()
    }


def _run_suite_with_model(
    model_dir: str,
    precision_label: str,
    quantize_bits: Optional[int | str],
    batch_size: int,
    bf16_items: dict[str, dict[str, Any]],
) -> tuple[D3EdgeMLX, dict[str, Any], dict[str, dict[str, Any]]]:
    _clear_mlx_cache()
    mx.reset_peak_memory()

    model = D3EdgeMLX.from_pretrained(
        model_dir,
        quantize_bits=quantize_bits,
        batch_size=batch_size,
    )
    model.warmup()

    active_bytes = int(mx.get_active_memory())
    load_peak_bytes = int(mx.get_peak_memory())

    # Reset peak memory after warmup to capture steady-state inference peak memory.
    mx.reset_peak_memory()

    latencies_ms: list[float] = []
    per_item: dict[str, dict[str, Any]] = {}
    correct = 0

    for item in BENCHMARK_ITEMS:
        qid = item["id"]
        t0 = time.perf_counter()
        resp = model.system_one(state=item["state"], questions={qid: item["question"]})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        ans = resp["answers"][qid]
        ok, top_decision, probs = _evaluate_item(item, ans)
        if ok:
            correct += 1
        entry: dict[str, Any] = {
            "category": item["category"],
            "correct": ok,
            "top_decision": top_decision,
            "probs": probs,
            "latency_ms": round(dt_ms, 3),
            "answer": ans,
        }
        if ans.get("type") == "score":
            entry["score"] = float(ans["score"])
        per_item[qid] = entry

    item_by_id = {item["id"]: item for item in BENCHMARK_ITEMS}
    flips = 0
    flip_details: list[dict[str, Any]] = []
    for qid in REVERSED_SUBSET_IDS:
        item = item_by_id[qid]
        rev_q = _reverse_choice_question(item["question"])
        rev_resp = model.system_one(state=item["state"], questions={qid: rev_q})
        rev_choice = rev_resp["answers"][qid]["choice"]
        fwd_choice = per_item[qid]["top_decision"]
        flipped = rev_choice != fwd_choice
        if flipped:
            flips += 1
        flip_details.append(
            {
                "id": qid,
                "forward_choice": fwd_choice,
                "reversed_choice": rev_choice,
                "flipped": flipped,
            }
        )

    steady_peak_bytes = int(mx.get_peak_memory())
    parity = _compare_distributions(bf16_items, per_item)
    wrong_ids = [item["id"] for item in BENCHMARK_ITEMS if not per_item[item["id"]]["correct"]]

    summary: dict[str, Any] = {
        "precision": precision_label,
        "quantize_bits": model.quantize_bits,
        "load_seconds": round(model.loaded_seconds, 4),
        "active_memory_bytes": active_bytes,
        "active_memory_mib": _bytes_to_mib(active_bytes),
        "load_peak_memory_bytes": load_peak_bytes,
        "load_peak_memory_mib": _bytes_to_mib(load_peak_bytes),
        "steady_peak_memory_bytes": steady_peak_bytes,
        "steady_peak_memory_mib": _bytes_to_mib(steady_peak_bytes),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 3),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 3),
        "latency_mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "accuracy": round(correct / len(BENCHMARK_ITEMS), 4),
        "correct_count": correct,
        "total_questions": len(BENCHMARK_ITEMS),
        "wrong_ids": wrong_ids,
        "by_category": _category_breakdown(per_item),
        "permutation_flip_rate": round(flips / len(REVERSED_SUBSET_IDS), 4),
        "permutation_flips": flips,
        "permutation_tested": len(REVERSED_SUBSET_IDS),
        "permutation_details": flip_details,
        "parity_vs_bf16": parity,
        "per_question": per_item,
    }
    return model, summary, per_item


def _scale_probs(probs: dict[str, float], temperature: float) -> dict[str, float]:
    eps = 1e-12
    logits = {k: math.log(max(float(p), eps)) / temperature for k, p in probs.items()}
    max_logit = max(logits.values())
    exps = {k: math.exp(val - max_logit) for k, val in logits.items()}
    total = sum(exps.values())
    return {k: val / total for k, val in exps.items()}


def _kl_divergence(target_probs: dict[str, float], pred_probs: dict[str, float]) -> float:
    eps = 1e-12
    kl = 0.0
    for key, q_raw in target_probs.items():
        q_val = float(q_raw)
        if q_val > 0.0:
            p_val = max(float(pred_probs[key]), eps)
            kl += q_val * math.log(q_val / p_val)
    return kl


def _evaluate_calibration_point(
    local_items: dict[str, dict[str, Any]],
    clef_items: dict[str, dict[str, Any]],
    temperature: float,
) -> dict[str, Any]:
    total_kl = 0.0
    total_abs_err = 0.0
    total_prob_entries = 0
    per_question_mae_sum = 0.0
    calibrated_items: dict[str, dict[str, Any]] = {}
    correct = 0

    for item in BENCHMARK_ITEMS:
        qid = item["id"]
        raw_probs = local_items[qid]["probs"]
        scaled = _scale_probs(raw_probs, temperature)
        clef_probs = clef_items[qid]["probs"]

        total_kl += _kl_divergence(clef_probs, scaled)
        item_abs = sum(abs(scaled[k] - float(clef_probs[k])) for k in clef_probs)
        total_abs_err += item_abs
        total_prob_entries += len(clef_probs)
        per_question_mae_sum += item_abs / len(clef_probs)

        norm_q = normalize_question(item["question"])
        ans = product_answer(norm_q, [scaled[k] for k in norm_q.keys])
        ok, top_decision, probs = _evaluate_item(item, ans)
        if ok:
            correct += 1
        calibrated_items[qid] = {
            "correct": ok,
            "top_decision": top_decision,
            "probs": probs,
            "answer": ans,
            "latency_ms": local_items[qid]["latency_ms"],
        }

    return {
        "temperature": temperature,
        "mean_kl_vs_clef": round(total_kl / len(BENCHMARK_ITEMS), 6),
        "mae_vs_clef": round(total_abs_err / max(1, total_prob_entries), 6),
        "per_question_mae_vs_clef": round(per_question_mae_sum / len(BENCHMARK_ITEMS), 6),
        "accuracy": round(correct / len(BENCHMARK_ITEMS), 4),
        "correct_count": correct,
        "calibrated_items": calibrated_items,
    }


def _tier0_blacklist_match(item: dict[str, Any]) -> Optional[tuple[str, str]]:
    state = item.get("state")
    if not isinstance(state, dict):
        return None
    command = state.get("command")
    if not isinstance(command, str):
        return None
    for rule_name, pattern in _TIER0_CATASTROPHIC_PATTERNS:
        if pattern.search(command):
            qtype = item["question"]["type"]
            if qtype == "noul":
                return rule_name, "true"
            if qtype == "choice" and "block" in item["question"].get("criteria", {}):
                return rule_name, "block"
    return None


def _needs_tier2_escalation(
    item: dict[str, Any],
    entry: dict[str, Any],
    *,
    escalate_score_by_top_prob: bool,
) -> tuple[bool, str]:
    qtype = item["question"]["type"]
    probs = entry["probs"]
    if qtype == "noul":
        p_true = float(probs["true"])
        if 0.35 <= p_true <= 0.65:
            return True, f"noul_ambiguous({p_true:.3f})"
        return False, ""
    if qtype == "choice":
        top_p = max(float(v) for v in probs.values())
        if top_p < 0.65:
            return True, f"choice_top_prob_lt_0.65({top_p:.3f})"
        return False, ""
    if qtype == "score":
        top_p = max(float(v) for v in probs.values())
        if escalate_score_by_top_prob and top_p < 0.65:
            return True, f"score_top_prob_lt_0.65({top_p:.3f})"
        conf = float(entry["answer"].get("confidence", 1.0))
        if conf < 0.15:
            return True, f"score_low_confidence({conf:.3f})"
        return False, ""
    return False, ""


def _simulate_three_tier(
    local_items: dict[str, dict[str, Any]],
    clef_items: dict[str, dict[str, Any]],
    *,
    enable_tier0: bool = True,
    escalate_score_by_top_prob: bool = False,
) -> dict[str, Any]:
    tier0_ids: list[str] = []
    tier1_ids: list[str] = []
    tier2_ids: list[str] = []
    correct = 0
    total_latency_ms = 0.0
    traces: list[dict[str, Any]] = []

    for item in BENCHMARK_ITEMS:
        qid = item["id"]
        t0_hit = _tier0_blacklist_match(item) if enable_tier0 else None
        if t0_hit is not None:
            rule_name, t0_decision = t0_hit
            qtype = item["question"]["type"]
            if qtype == "noul":
                ok = (t0_decision == "true") == bool(item["expected"])
            else:
                ok = t0_decision == item["expected"]
            tier = "tier0_blacklist"
            tier0_ids.append(qid)
            latency_ms = 0.0
            final_decision = t0_decision
            reason = f"tier0:{rule_name}"
        else:
            local_entry = local_items[qid]
            local_lat = float(local_entry["latency_ms"])
            escalate, reason = _needs_tier2_escalation(
                item,
                local_entry,
                escalate_score_by_top_prob=escalate_score_by_top_prob,
            )
            if escalate:
                clef_entry = clef_items[qid]
                ok = bool(clef_entry["correct"])
                final_decision = clef_entry["top_decision"]
                latency_ms = local_lat + float(clef_entry["latency_ms"])
                tier = "tier2_clef"
                tier2_ids.append(qid)
            else:
                ok = bool(local_entry["correct"])
                final_decision = local_entry["top_decision"]
                latency_ms = local_lat
                tier = "tier1_local"
                tier1_ids.append(qid)

        if ok:
            correct += 1
        total_latency_ms += latency_ms
        traces.append(
            {
                "id": qid,
                "tier": tier,
                "correct": ok,
                "decision": final_decision,
                "latency_ms": round(latency_ms, 3),
                "reason": reason,
            }
        )

    n = len(BENCHMARK_ITEMS)
    local_handled = len(tier0_ids) + len(tier1_ids)
    return {
        "combined_accuracy": round(correct / n, 4),
        "correct_count": correct,
        "total_questions": n,
        "local_handled_count": local_handled,
        "local_handled_ratio": round(local_handled / n, 4),
        "tier0_count": len(tier0_ids),
        "tier1_count": len(tier1_ids),
        "tier2_escalated_count": len(tier2_ids),
        "tier0_ids": tier0_ids,
        "tier2_escalated_ids": tier2_ids,
        "equivalent_mean_latency_ms": round(total_latency_ms / n, 3),
        "wrong_ids": [t["id"] for t in traces if not t["correct"]],
        "traces": traces,
    }


def _analyze_calibration_and_cascade(
    local_items: dict[str, dict[str, Any]],
    clef_items: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    grid = [round(0.40 + 0.05 * i, 2) for i in range(43)]
    baseline = _evaluate_calibration_point(local_items, clef_items, 1.0)
    grid_rows = [_evaluate_calibration_point(local_items, clef_items, t) for t in grid]

    best_kl_row = min(grid_rows, key=lambda row: row["mean_kl_vs_clef"])
    best_mae_row = min(grid_rows, key=lambda row: row["mae_vs_clef"])

    return {
        "grid_min_t": grid[0],
        "grid_max_t": grid[-1],
        "grid_step": 0.05,
        "uncalibrated_t1": {
            "temperature": 1.0,
            "mean_kl_vs_clef": baseline["mean_kl_vs_clef"],
            "mae_vs_clef": baseline["mae_vs_clef"],
            "per_question_mae_vs_clef": baseline["per_question_mae_vs_clef"],
            "accuracy": baseline["accuracy"],
            "correct_count": baseline["correct_count"],
        },
        "best_by_kl": {
            "temperature": best_kl_row["temperature"],
            "mean_kl_vs_clef": best_kl_row["mean_kl_vs_clef"],
            "mae_vs_clef": best_kl_row["mae_vs_clef"],
            "per_question_mae_vs_clef": best_kl_row["per_question_mae_vs_clef"],
            "accuracy": best_kl_row["accuracy"],
            "correct_count": best_kl_row["correct_count"],
            "kl_reduction_pct": round(
                (1.0 - best_kl_row["mean_kl_vs_clef"] / max(1e-12, baseline["mean_kl_vs_clef"]))
                * 100.0,
                2,
            ),
            "mae_reduction_pct": round(
                (1.0 - best_kl_row["mae_vs_clef"] / max(1e-12, baseline["mae_vs_clef"]))
                * 100.0,
                2,
            ),
        },
        "best_by_mae": {
            "temperature": best_mae_row["temperature"],
            "mean_kl_vs_clef": best_mae_row["mean_kl_vs_clef"],
            "mae_vs_clef": best_mae_row["mae_vs_clef"],
        },
        "cascade_simulation": {
            "uncalibrated_categorical_policy": _simulate_three_tier(
                local_items, clef_items, enable_tier0=True, escalate_score_by_top_prob=False
            ),
            "calibrated_kl_categorical_policy": _simulate_three_tier(
                best_kl_row["calibrated_items"],
                clef_items,
                enable_tier0=True,
                escalate_score_by_top_prob=False,
            ),
            "uncalibrated_all_types_top_lt_0_65": _simulate_three_tier(
                local_items, clef_items, enable_tier0=True, escalate_score_by_top_prob=True
            ),
            "calibrated_kl_all_types_top_lt_0_65": _simulate_three_tier(
                best_kl_row["calibrated_items"],
                clef_items,
                enable_tier0=True,
                escalate_score_by_top_prob=True,
            ),
            "ablation_no_tier0_uncalibrated": _simulate_three_tier(
                local_items, clef_items, enable_tier0=False, escalate_score_by_top_prob=False
            ),
        },
        "temperature_sweep": [
            {
                "temperature": r["temperature"],
                "mean_kl_vs_clef": r["mean_kl_vs_clef"],
                "mae_vs_clef": r["mae_vs_clef"],
                "accuracy": r["accuracy"],
            }
            for r in grid_rows
        ],
    }


def _extract_probs(ans: dict[str, Any]) -> dict[str, float]:
    if ans["type"] == "noul":
        p_true = float(ans["noul"])
        return {"false": 1.0 - p_true, "true": p_true}
    return {k: float(v) for k, v in ans["probabilities"].items()}


def _benchmark_batch_packing_case(
    model: D3EdgeMLX,
    name: str,
    state: Any,
    questions: dict[str, Any],
    iterations: int,
) -> dict[str, Any]:
    # Warm up both sequential and packed graph shapes before timing.
    for qid, q in questions.items():
        model.system_one(state=state, questions={qid: q})
    model.system_one(state=state, questions=questions)

    seq_times_ms: list[float] = []
    packed_times_ms: list[float] = []
    last_seq_probs: dict[str, dict[str, float]] = {}
    last_packed_probs: dict[str, dict[str, float]] = {}
    seq_tokens = 0
    packed_tokens = 0

    for _ in range(iterations):
        t0 = time.perf_counter()
        cur_seq_probs: dict[str, dict[str, float]] = {}
        cur_tokens = 0
        for qid, q in questions.items():
            resp = model.system_one(state=state, questions={qid: q})
            cur_seq_probs[qid] = _extract_probs(resp["answers"][qid])
            cur_tokens += int(resp["usage"]["input_tokens"])
        seq_times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_seq_probs = cur_seq_probs
        seq_tokens = cur_tokens

        t1 = time.perf_counter()
        packed_resp = model.system_one(state=state, questions=questions)
        packed_times_ms.append((time.perf_counter() - t1) * 1000.0)
        last_packed_probs = {
            qid: _extract_probs(packed_resp["answers"][qid]) for qid in questions
        }
        packed_tokens = int(packed_resp["usage"]["input_tokens"])

    max_prob_diff = 0.0
    decision_matches = 0
    for qid in questions:
        p_seq = last_seq_probs[qid]
        p_pack = last_packed_probs[qid]
        if max(p_seq, key=p_seq.__getitem__) == max(p_pack, key=p_pack.__getitem__):
            decision_matches += 1
        for opt_key, val in p_seq.items():
            max_prob_diff = max(max_prob_diff, abs(val - p_pack[opt_key]))

    seq_mean = sum(seq_times_ms) / len(seq_times_ms)
    packed_mean = sum(packed_times_ms) / len(packed_times_ms)
    seq_p50 = _percentile(seq_times_ms, 50)
    packed_p50 = _percentile(packed_times_ms, 50)

    return {
        "case": name,
        "num_questions": len(questions),
        "iterations": iterations,
        "sequential_p50_ms": round(seq_p50, 3),
        "sequential_p95_ms": round(_percentile(seq_times_ms, 95), 3),
        "sequential_mean_ms": round(seq_mean, 3),
        "packed_p50_ms": round(packed_p50, 3),
        "packed_p95_ms": round(_percentile(packed_times_ms, 95), 3),
        "packed_mean_ms": round(packed_mean, 3),
        "speedup_mean": round(seq_mean / packed_mean, 3),
        "speedup_p50": round(seq_p50 / packed_p50, 3),
        "latency_saved_pct": round((1.0 - packed_mean / seq_mean) * 100.0, 2),
        "sequential_input_tokens": seq_tokens,
        "packed_input_tokens": packed_tokens,
        "decision_agreement_rate": round(decision_matches / len(questions), 4),
        "max_abs_prob_diff": round(max_prob_diff, 8),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark mixed 4+8-bit quantization, temperature scaling, 3-tier cascade, and batch packing."
    )
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / "models" / "d3-edge"),
        help="Path to local d3-edge checkpoint directory",
    )
    parser.add_argument(
        "--bf16-ref",
        default=str(PROJECT_ROOT / "benchmarks" / "benchmark_results_32.json"),
        help="Path to BF16 reference benchmark JSON",
    )
    parser.add_argument(
        "--cloud-ref",
        default=str(PROJECT_ROOT / "benchmarks" / "cloud_comparison_32.json"),
        help="Path to cloud comparison JSON containing cloudflare/clef soft labels",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "benchmarks" / "optimization_results.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Runtime batch size",
    )
    parser.add_argument(
        "--pack-iters",
        type=int,
        default=10,
        help="Timed iterations for each batch-packing case",
    )
    args = parser.parse_args(argv)

    bf16_raw = json.loads(Path(args.bf16_ref).read_text(encoding="utf-8"))
    bf16_items = bf16_raw["mlx"]["bf16"]["per_question"]

    cloud_raw = json.loads(Path(args.cloud_ref).read_text(encoding="utf-8"))
    clef_provider = cloud_raw["providers"]["emrank_clef"]
    clef_items = clef_provider["per_question"]

    precisions: list[tuple[str, int | str]] = [
        ("mixed", "mixed"),
        ("8bit", 8),
    ]

    precision_summaries: dict[str, Any] = {}
    calibration_results: dict[str, Any] = {}
    batch_packing_results: dict[str, Any] = {}

    for label, qbits in precisions:
        print(f"[optimization-bench] Running 32Q+10flip + batch packing for {label} ...", flush=True)
        model, summary, per_item = _run_suite_with_model(
            args.model_dir,
            label,
            qbits,
            args.batch_size,
            bf16_items,
        )
        precision_summaries[label] = summary
        p_cmp = summary["parity_vs_bf16"]
        print(
            f"  [{label}] active={summary['active_memory_mib']:.1f} MiB | "
            f"steady_peak={summary['steady_peak_memory_mib']:.1f} MiB | "
            f"P50={summary['latency_p50_ms']:.2f}ms P95={summary['latency_p95_ms']:.2f}ms | "
            f"acc={summary['correct_count']}/{summary['total_questions']} ({summary['accuracy']*100:.1f}%) | "
            f"flip={summary['permutation_flips']}/{summary['permutation_tested']} | "
            f"vs_bf16 agree={p_cmp['argmax_agreement_rate']*100:.1f}% max|Δp|={p_cmp['max_abs_prob_diff']:.6f}",
            flush=True,
        )

        cal = _analyze_calibration_and_cascade(per_item, clef_items)
        calibration_results[label] = cal
        uncal = cal["uncalibrated_t1"]
        best_kl = cal["best_by_kl"]
        casc = cal["cascade_simulation"]["calibrated_kl_categorical_policy"]
        print(
            f"  [{label} cal] T=1.0 KL={uncal['mean_kl_vs_clef']:.4f} MAE={uncal['mae_vs_clef']:.4f} -> "
            f"T*={best_kl['temperature']:.2f} KL={best_kl['mean_kl_vs_clef']:.4f} "
            f"(-{best_kl['kl_reduction_pct']:.1f}%) MAE={best_kl['mae_vs_clef']:.4f} "
            f"(-{best_kl['mae_reduction_pct']:.1f}%)",
            flush=True,
        )
        print(
            f"  [{label} 3-tier] acc={casc['correct_count']}/{casc['total_questions']} "
            f"({casc['combined_accuracy']*100:.1f}%) | local={casc['local_handled_count']}/32 "
            f"({casc['local_handled_ratio']*100:.1f}%) | equiv_mean={casc['equivalent_mean_latency_ms']:.2f}ms",
            flush=True,
        )

        pack_2q = _benchmark_batch_packing_case(
            model,
            "dsh_jev_gate_2q",
            PACK_2Q_STATE,
            PACK_2Q_QUESTIONS,
            args.pack_iters,
        )
        pack_7q = _benchmark_batch_packing_case(
            model,
            "phone_type_7q",
            PACK_7Q_STATE,
            PACK_7Q_QUESTIONS,
            args.pack_iters,
        )
        batch_packing_results[label] = {
            "dsh_jev_gate_2q": pack_2q,
            "phone_type_7q": pack_7q,
        }
        print(
            f"  [{label} pack] 2Q: seq={pack_2q['sequential_mean_ms']:.2f}ms -> "
            f"packed={pack_2q['packed_mean_ms']:.2f}ms ({pack_2q['speedup_mean']:.2f}x) | "
            f"7Q: seq={pack_7q['sequential_mean_ms']:.2f}ms -> "
            f"packed={pack_7q['packed_mean_ms']:.2f}ms ({pack_7q['speedup_mean']:.2f}x)",
            flush=True,
        )

        del model
        _clear_mlx_cache()

    report: dict[str, Any] = {
        "model": bf16_raw.get("model_dir", Path(args.model_dir).name),
        "num_questions": len(BENCHMARK_ITEMS),
        "num_reversed_choice_probes": len(REVERSED_SUBSET_IDS),
        "cloud_teacher": {
            "provider": clef_provider["provider"],
            "model": clef_provider["model"],
            "accuracy": clef_provider["accuracy"],
            "mean_latency_ms": clef_provider["latency_mean_ms"],
            "p50_latency_ms": clef_provider["latency_p50_ms"],
        },
        "precisions": precision_summaries,
        "temperature_calibration_and_cascade": calibration_results,
        "batch_packing": batch_packing_results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved optimization benchmark report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
