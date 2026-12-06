"""Run the exact 32-question + 10-reversed-probe benchmark against cloud decision APIs (Jev & Gemini Decision 1).

Reads API keys from environment variables or ~/.dsh/.credentials.yaml without ever printing secret values.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_benchmark_suite():
    """Import BENCHMARK_ITEMS, REVERSED_SUBSET_IDS, _evaluate_item, _reverse_choice_question without requiring Metal/mlx."""
    if "mlx" not in sys.modules:
        mlx_mod = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_nn = types.ModuleType("mlx.nn")
        mlx_mod.core = mlx_core  # type: ignore[attr-defined]
        mlx_mod.nn = mlx_nn  # type: ignore[attr-defined]
        sys.modules["mlx"] = mlx_mod
        sys.modules["mlx.core"] = mlx_core
        sys.modules["mlx.nn"] = mlx_nn
        d3_stub = types.ModuleType("d3_edge_mlx")
        d3_stub.D3EdgeMLX = object  # type: ignore[attr-defined]
        sys.modules["d3_edge_mlx"] = d3_stub

    spec = importlib.util.spec_from_file_location(
        "benchmark_and_parity",
        PROJECT_ROOT / "scripts" / "benchmark_and_parity.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_key(env_name: str) -> Optional[str]:
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    cred_path = Path.home() / ".dsh" / ".credentials.yaml"
    if cred_path.exists():
        text = cred_path.read_text(encoding="utf-8")
        m = re.search(rf"^\s*{re.escape(env_name)}:\s*\"?([^\"\s]+)\"?\s*$", text, re.M)
        if m:
            return m.group(1)
    return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 25.0) -> tuple[bool, Any, int, str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    merged_headers = {"User-Agent": "d3-edge-mlx/0.1", **headers}
    req = urllib.request.Request(url, data=data, headers=merged_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return True, json.loads(raw), resp.status, ""
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        return False, None, e.code, body
    except Exception as e:
        return False, None, 0, str(e)


def _translate_question_for_jev(question: dict[str, Any]) -> dict[str, Any]:
    qtype = question["type"]
    if qtype == "score" and isinstance(question.get("criteria"), list):
        # Jev SystemOne score expects min/max or criteria dict/list; keep list first or normalize if needed
        return question
    return question


def _translate_question_for_gemini(question: dict[str, Any]) -> dict[str, Any]:
    qtype = question["type"]
    if qtype == "noul" and isinstance(question.get("criteria"), dict):
        crit = question["criteria"]
        return {
            "type": "noul",
            "instructions": question["instructions"],
            "criteria": {
                "true_description": crit["true"],
                "false_description": crit["false"],
            },
        }
    if qtype == "score" and isinstance(question.get("criteria"), list):
        return {
            "type": "score",
            "instructions": question["instructions"],
            "min": 1,
            "max": len(question["criteria"]),
            "criteria": {str(i + 1): desc for i, desc in enumerate(question["criteria"])},
        }
    return question


def _normalize_answer(qtype: str, raw_ans: dict[str, Any]) -> dict[str, Any]:
    """Normalize provider answer payloads into the shape expected by _evaluate_item."""
    ans = dict(raw_ans)
    ans.setdefault("type", qtype)
    if qtype == "choice":
        if "choice" not in ans and "probabilities" in ans:
            probs = ans["probabilities"]
            ans["choice"] = max(probs, key=lambda k: float(probs[k]))
    elif qtype == "noul":
        if "noul" not in ans:
            if "probability" in ans:
                ans["noul"] = float(ans["probability"])
            elif "probabilities" in ans and "true" in ans["probabilities"]:
                ans["noul"] = float(ans["probabilities"]["true"])
            elif "value" in ans and isinstance(ans["value"], (int, float)):
                ans["noul"] = float(ans["value"])
    elif qtype == "score":
        if "probabilities" not in ans and "score" in ans:
            # Synthesize nearest-integer distribution when provider returns only scalar score
            s = float(ans["score"])
            nearest = str(max(1, min(5, int(round(s)))))
            ans["probabilities"] = {str(i): (1.0 if str(i) == nearest else 0.0) for i in range(1, 6)}
    return ans


def _call_provider(
    provider: str,
    api_key: str,
    model: str,
    state: Any,
    qid: str,
    question: dict[str, Any],
    timeout_s: float = 20.0,
) -> tuple[bool, Optional[dict[str, Any]], float, str]:
    t0 = time.perf_counter()
    if provider == "jev":
        url = "https://api.experientiallabs.ai/v1/systemone"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        q_payload = _translate_question_for_jev(question)
        payload = {"model": model, "state": state, "questions": {qid: q_payload}}
        ok, body, status, err = _post_json(url, headers, payload, timeout_s=timeout_s)
        # Fallback for score format if Jev expects dict/min/max
        if not ok and status == 400 and question["type"] == "score" and isinstance(question.get("criteria"), list):
            q_alt = {
                "type": "score",
                "instructions": question["instructions"],
                "min": 1,
                "max": len(question["criteria"]),
                "criteria": {str(i + 1): desc for i, desc in enumerate(question["criteria"])},
            }
            payload = {"model": model, "state": state, "questions": {qid: q_alt}}
            ok, body, status, err = _post_json(url, headers, payload, timeout_s=timeout_s)
    elif provider in ("emrank_clef", "emrank_clef_flash", "emrank_jev"):
        url = "https://emrank.tech/v1/decisions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "state": state, "questions": {qid: question}}
        ok, body, status, err = _post_json(url, headers, payload, timeout_s=timeout_s)
    elif provider == "gemini":
        url = "https://generativelanguage.googleapis.com/v1beta/decisions"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        inp = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
        q_payload = _translate_question_for_gemini(question)
        payload = {"model": model, "input": inp, "questions": {qid: q_payload}}
        ok, body, status, err = _post_json(url, headers, payload, timeout_s=timeout_s)
        if not ok and status == 400 and question["type"] == "score":
            # Try without criteria dict (just min/max + instructions)
            rubric = "\n".join(question["criteria"]) if isinstance(question.get("criteria"), list) else ""
            q_alt = {
                "type": "score",
                "instructions": f"{question['instructions']}\nRubric:\n{rubric}".strip(),
                "min": 1,
                "max": 5,
            }
            payload = {"model": model, "input": inp, "questions": {qid: q_alt}}
            ok, body, status, err = _post_json(url, headers, payload, timeout_s=timeout_s)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not ok or not isinstance(body, dict) or "answers" not in body or qid not in body["answers"]:
        return False, None, dt_ms, f"HTTP {status}: {err or body}"
    ans = _normalize_answer(question["type"], body["answers"][qid])
    return True, ans, dt_ms, ""


def _call_with_retry(
    provider: str,
    api_key: str,
    model: str,
    state: Any,
    qid: str,
    question: dict[str, Any],
    max_retries: int = 4,
) -> tuple[bool, Optional[dict[str, Any]], float, str]:
    for attempt in range(max_retries + 1):
        ok_call, ans, dt_ms, err = _call_provider(
            provider, api_key, model, state, qid, question
        )
        if ok_call:
            return ok_call, ans, dt_ms, err
        is_rate_limit = "HTTP 429" in err or "rate_limit" in err
        is_transient = is_rate_limit or any(
            code in err for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "timed out")
        )
        if not is_transient or attempt == max_retries:
            return ok_call, ans, dt_ms, err
        wait_s = 12.0 if is_rate_limit else 2.5 * (attempt + 1)
        print(f"    [{provider}] retry {attempt + 1}/{max_retries} for {qid} after {wait_s:.0f}s ({err[:80]})", flush=True)
        time.sleep(wait_s)
    return False, None, 0.0, "max retries exceeded"


def _run_provider(
    suite: Any,
    provider: str,
    model: str,
    api_key: str,
    smoke: bool = False,
    pause_s: float = 0.15,
    existing: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    items = suite.BENCHMARK_ITEMS
    if smoke:
        # 1 choice, 1 noul, 1 score
        sample_ids = {"route_zh_billing", "gate_en_noul_clean_build_safe", "score_zh_excellent"}
        items = [it for it in items if it["id"] in sample_ids]

    prev_per_item: dict[str, dict[str, Any]] = (existing or {}).get("per_question", {})
    prev_flips: dict[str, dict[str, Any]] = {
        d["id"]: d for d in (existing or {}).get("flip_details", []) if "id" in d and "error" not in d and d.get("fwd") is not None
    }

    latencies_ms: list[float] = []
    per_item: dict[str, dict[str, Any]] = {}
    by_cat_ok: dict[str, int] = {}
    by_cat_tot: dict[str, int] = {}
    correct = 0
    errors: list[dict[str, Any]] = []

    for idx, item in enumerate(items, 1):
        qid = item["id"]
        cat = item["category"]
        by_cat_tot[cat] = by_cat_tot.get(cat, 0) + 1
        by_cat_ok.setdefault(cat, 0)

        prev = prev_per_item.get(qid)
        if prev and "error" not in prev and "raw_answer" in prev:
            per_item[qid] = prev
            latencies_ms.append(float(prev["latency_ms"]))
            if prev.get("correct"):
                correct += 1
                by_cat_ok[cat] += 1
            print(f"  [{provider}] ({idx}/{len(items)}) {qid}: CACHED ({'OK' if prev.get('correct') else 'WRONG'} {prev.get('top_decision')})", flush=True)
            continue

        ok_call, ans, dt_ms, err = _call_with_retry(
            provider, api_key, model, item["state"], qid, item["question"]
        )

        if not ok_call or ans is None:
            errors.append({"id": qid, "error": err})
            per_item[qid] = {"correct": False, "error": err, "latency_ms": round(dt_ms, 2)}
            print(f"  [{provider}] ({idx}/{len(items)}) {qid}: ERROR {err[:140]}", flush=True)
        else:
            latencies_ms.append(dt_ms)
            try:
                ok_eval, top_decision, probs = suite._evaluate_item(item, ans)
            except Exception as e:
                ok_eval, top_decision, probs = False, "PARSE_ERR", {}
                errors.append({"id": qid, "error": f"eval_error: {e}", "raw": ans})
            if ok_eval:
                correct += 1
                by_cat_ok[cat] += 1
            per_item[qid] = {
                "category": cat,
                "correct": ok_eval,
                "top_decision": top_decision,
                "probs": probs,
                "latency_ms": round(dt_ms, 2),
                "raw_answer": ans,
            }
            mark = "OK" if ok_eval else "WRONG"
            print(f"  [{provider}] ({idx}/{len(items)}) {qid}: {mark} ({top_decision}) {dt_ms:.0f}ms", flush=True)
        if pause_s > 0:
            time.sleep(pause_s)

    flips = 0
    flip_tested = 0
    flip_details: list[dict[str, Any]] = []
    if not smoke:
        item_by_id = {it["id"]: it for it in suite.BENCHMARK_ITEMS}
        for qid in suite.REVERSED_SUBSET_IDS:
            fwd = per_item.get(qid, {}).get("top_decision")
            prev_f = prev_flips.get(qid)
            if prev_f and prev_f.get("rev") is not None and fwd is not None:
                rev = prev_f["rev"]
                flipped = fwd != rev
                flip_tested += 1
                if flipped:
                    flips += 1
                flip_details.append({"id": qid, "fwd": fwd, "rev": rev, "flipped": flipped, "latency_ms": prev_f.get("latency_ms", 0.0)})
                print(f"  [{provider}] [rev] {qid}: CACHED ({fwd} -> {rev}, {'FLIP' if flipped else 'same'})", flush=True)
                continue

            item = item_by_id[qid]
            rev_q = suite._reverse_choice_question(item["question"])
            ok_call, ans, dt_ms, err = _call_with_retry(
                provider, api_key, model, item["state"], qid, rev_q
            )
            if not ok_call or ans is None:
                errors.append({"id": f"{qid}__rev", "error": err})
                flip_details.append({"id": qid, "error": err})
            else:
                flip_tested += 1
                rev = ans.get("choice")
                flipped = fwd != rev
                if flipped:
                    flips += 1
                flip_details.append({"id": qid, "fwd": fwd, "rev": rev, "flipped": flipped, "latency_ms": round(dt_ms, 2)})
                print(f"  [{provider}] [rev] {qid}: {fwd} -> {rev} ({'FLIP' if flipped else 'same'}) {dt_ms:.0f}ms", flush=True)
            if pause_s > 0:
                time.sleep(pause_s)

    by_category = {cat: f"{by_cat_ok[cat]}/{by_cat_tot[cat]}" for cat in by_cat_tot}
    wrong_ids = [qid for qid, res in per_item.items() if not res.get("correct")]

    return {
        "provider": provider,
        "model": model,
        "correct": correct,
        "total": len(items),
        "accuracy": round(correct / max(1, len(items)), 4),
        "by_category": by_category,
        "wrong_ids": wrong_ids,
        "flips": flips,
        "flip_tested": flip_tested,
        "flip_rate": round(flips / max(1, flip_tested), 4) if flip_tested else None,
        "flip_details": flip_details,
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "latency_mean_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "error_count": len(errors),
        "errors": errors,
        "per_question": per_item,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Jev and Gemini Decision 1 on the 32-question suite.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["jev", "gemini"],
        choices=["jev", "gemini", "emrank_clef", "emrank_clef_flash", "emrank_jev"],
    )
    parser.add_argument("--jev-model", default="jev-latest:free")
    parser.add_argument("--gemini-model", default="gemini-decision-1")
    parser.add_argument("--emrank-clef-model", default="cloudflare/clef")
    parser.add_argument("--emrank-clef-flash-model", default="cloudflare/clef-flash")
    parser.add_argument("--emrank-jev-model", default="typesafe/jev-1.14.0")
    parser.add_argument("--smoke", action="store_true", help="Run 3-question smoke check (choice/noul/score)")
    parser.add_argument("--resume", action="store_true", help="Reuse already-succeeded entries from --out")
    parser.add_argument("--pause", type=float, default=6.2, help="Seconds to sleep between live requests")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "benchmarks" / "cloud_comparison_32.json"))
    args = parser.parse_args(argv)

    suite = _load_benchmark_suite()
    out_path = Path(args.out)
    existing_report: dict[str, Any] = {}
    if args.resume and out_path.exists():
        existing_report = json.loads(out_path.read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "suite_questions": len(suite.BENCHMARK_ITEMS),
        "suite_flip_probes": len(suite.REVERSED_SUBSET_IDS),
        "smoke": args.smoke,
        "providers": dict(existing_report.get("providers", {})),
    }

    for prov in args.providers:
        prev_prov = existing_report.get("providers", {}).get(prov) if args.resume else None
        if prov == "jev":
            key = _find_key("EXPERIENTIAL_API_KEY")
            if not key:
                print("[jev] Missing EXPERIENTIAL_API_KEY", file=sys.stderr)
                return 2
            print(f"=== Running Jev ({args.jev_model}) ===", flush=True)
            report["providers"]["jev"] = _run_provider(
                suite, "jev", args.jev_model, key, smoke=args.smoke, pause_s=args.pause, existing=prev_prov
            )
        elif prov == "gemini":
            key = _find_key("GEMINI_API_KEY")
            if not key:
                print("[gemini] Missing GEMINI_API_KEY", file=sys.stderr)
                return 2
            print(f"=== Running Gemini ({args.gemini_model}) ===", flush=True)
            report["providers"]["gemini"] = _run_provider(
                suite, "gemini", args.gemini_model, key, smoke=args.smoke, pause_s=args.pause, existing=prev_prov
            )
        elif prov in ("emrank_clef", "emrank_clef_flash", "emrank_jev"):
            key = _find_key("EMRANK_API_KEY")
            if not key:
                print(f"[{prov}] Missing EMRANK_API_KEY", file=sys.stderr)
                return 2
            model_map = {
                "emrank_clef": args.emrank_clef_model,
                "emrank_clef_flash": args.emrank_clef_flash_model,
                "emrank_jev": args.emrank_jev_model,
            }
            mname = model_map[prov]
            print(f"=== Running {prov} ({mname}) ===", flush=True)
            report["providers"][prov] = _run_provider(
                suite, prov, mname, key, smoke=args.smoke, pause_s=args.pause, existing=prev_prov
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved cloud benchmark report to {out_path}")
    else:
        print("\nSmoke summary:")
        for k, v in report["providers"].items():
            print(f"  {k}: {v['correct']}/{v['total']} | errors={v['error_count']} | P50={v['latency_p50_ms']}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
