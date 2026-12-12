"""Milestone 3 — fixed evaluation harness, random baseline, dual-run consistency, and failure attribution.

Usage:
    python scripts/06_eval_harness.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_loop import eval_harness  # noqa: E402
from vla_loop.paths import REPO_ROOT  # noqa: E402


def _save_run(out_dir: Path, summary: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [json.dumps(e, separators=(",", ":")) for e in episodes]
    (out_dir / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run fixed evaluation harness + dual-run consistency + ablations.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (capped at 4).")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "eval")
    args = ap.parse_args(argv)

    cases = eval_harness.build_fixed_eval_suite()
    ckpt_root = REPO_ROOT / "outputs" / "checkpoints"
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Random baseline
    rand_sum, rand_eps = eval_harness.run_eval_suite(
        cases, policy_name="random_baseline", policy_kind="random", workers=args.workers
    )
    _save_run(out_root / "random_baseline", rand_sum, rand_eps)

    # 2. Primary BC policy (N=79, relative obs, delta action chunk=8) — TWO independent same-seed runs
    p_n79 = ckpt_root / "bc_rel_chunk8_n79" / "policy.pt"
    n79_sum1, n79_eps1 = eval_harness.run_eval_suite(
        cases, policy_name="bc_rel_chunk8_n79_run1", policy_kind="bc", ckpt_path=p_n79, workers=args.workers
    )
    n79_sum2, n79_eps2 = eval_harness.run_eval_suite(
        cases, policy_name="bc_rel_chunk8_n79_run2", policy_kind="bc", ckpt_path=p_n79, workers=args.workers
    )
    _save_run(out_root / "bc_rel_chunk8_n79_run1", n79_sum1, n79_eps1)
    _save_run(out_root / "bc_rel_chunk8_n79_run2", n79_sum2, n79_eps2)
    cons_n79 = eval_harness.compare_dual_runs(n79_sum1, n79_eps1, n79_sum2, n79_eps2)

    # 3. Spike 50-episode BC policy (N=50) — TWO independent same-seed runs
    p_n50 = ckpt_root / "bc_spike_n50" / "policy.pt"
    n50_sum1, n50_eps1 = eval_harness.run_eval_suite(
        cases, policy_name="bc_spike_n50_run1", policy_kind="bc", ckpt_path=p_n50, workers=args.workers
    )
    n50_sum2, n50_eps2 = eval_harness.run_eval_suite(
        cases, policy_name="bc_spike_n50_run2", policy_kind="bc", ckpt_path=p_n50, workers=args.workers
    )
    _save_run(out_root / "bc_spike_n50_run1", n50_sum1, n50_eps1)
    _save_run(out_root / "bc_spike_n50_run2", n50_sum2, n50_eps2)
    cons_n50 = eval_harness.compare_dual_runs(n50_sum1, n50_eps1, n50_sum2, n50_eps2)

    # 4. Ablation: absolute_only obs + single-step (chunk=1)
    p_abs = ckpt_root / "bc_abs_step1_n79" / "policy.pt"
    abs_sum, abs_eps = eval_harness.run_eval_suite(
        cases, policy_name="bc_abs_step1_n79", policy_kind="bc", ckpt_path=p_abs, workers=args.workers
    )
    _save_run(out_root / "bc_abs_step1_n79", abs_sum, abs_eps)

    # Collect representative concrete failure cases across all distinct failure buckets
    rep_failures: dict[str, list[dict[str, Any]]] = {}
    for pol_label, eps in (
        ("bc_rel_chunk8_n79", n79_eps1),
        ("bc_spike_n50", n50_eps1),
        ("bc_abs_step1_n79", abs_eps),
    ):
        for e in eps:
            fb = e["failure_bucket"]
            if fb is None:
                continue
            bucket_list = rep_failures.setdefault(fb, [])
            if len(bucket_list) < 3:
                bucket_list.append({"policy": pol_label, **e})

    rand_id_pct = round(rand_sum["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2)
    rand_all_pct = rand_sum["overall"]["success_pct"]
    n50_id_pct = round(n50_sum1["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2)
    n79_id_pct = round(n79_sum1["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2)

    kill_consistency_ok = cons_n79["spike_kill_consistency_pass"] and cons_n50["spike_kill_consistency_pass"]
    kill_margin_n50_ok = (n50_id_pct - rand_id_pct) >= 10.0 and (n50_sum1["overall"]["success_pct"] - rand_all_pct) >= 10.0
    kill_margin_n79_ok = (n79_id_pct - rand_id_pct) >= 10.0 and (n79_sum1["overall"]["success_pct"] - rand_all_pct) >= 10.0

    verdict = "CONTINUE" if (kill_consistency_ok and kill_margin_n50_ok and kill_margin_n79_ok) else "PIVOT_OR_FIX"

    master_report = {
        "triple": n79_sum1["triple"],
        "spike_verdict": {
            "decision": verdict,
            "kill_1_same_seed_diff_le_20pct": kill_consistency_ok,
            "kill_2_bc_n50_beats_random_by_ge_10pt": kill_margin_n50_ok,
            "kill_2_bc_n79_beats_random_by_ge_10pt": kill_margin_n79_ok,
            "random_t1_id_pct": rand_id_pct,
            "random_overall_pct": rand_all_pct,
            "bc_spike_n50_t1_id_pct": n50_id_pct,
            "bc_spike_n50_overall_pct": n50_sum1["overall"]["success_pct"],
            "bc_rel_chunk8_n79_t1_id_pct": n79_id_pct,
            "bc_rel_chunk8_n79_overall_pct": n79_sum1["overall"]["success_pct"],
            "bc_abs_step1_n79_t1_id_pct": round(abs_sum["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2),
            "bc_abs_step1_n79_overall_pct": abs_sum["overall"]["success_pct"],
        },
        "dual_run_consistency": {
            "bc_rel_chunk8_n79": cons_n79,
            "bc_spike_n50": cons_n50,
        },
        "summaries": {
            "random_baseline": rand_sum,
            "bc_spike_n50_run1": n50_sum1,
            "bc_rel_chunk8_n79_run1": n79_sum1,
            "bc_abs_step1_n79": abs_sum,
        },
        "distinct_failure_buckets_observed": sorted(rep_failures.keys()),
        "representative_failure_cases": rep_failures,
    }
    (out_root / "spike_eval_report.json").write_text(
        json.dumps(master_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "spike_verdict": master_report["spike_verdict"],
        "dual_run_consistency": master_report["dual_run_consistency"],
        "distinct_failure_buckets_observed": master_report["distinct_failure_buckets_observed"],
        "failure_buckets_n79": n79_sum1["failure_buckets"],
        "failure_buckets_n50": n50_sum1["failure_buckets"],
        "failure_buckets_abs": abs_sum["failure_buckets"],
        "by_family_n79": {k: v["success_rate"] for k, v in n79_sum1["by_family"].items()},
        "by_family_n50": {k: v["success_rate"] for k, v in n50_sum1["by_family"].items()},
        "by_family_abs": {k: v["success_rate"] for k, v in abs_sum["by_family"].items()},
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
