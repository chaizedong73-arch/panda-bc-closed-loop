"""Fast deterministic smoke evaluation for CI and clean-environment verification.

Runs both committed task families (`pick_place_lowdim` and `push_cube_lowdim`) on a
fixed 4-seed subset twice each (+ random baseline) and enforces:
  1. Exact same-seed dual-run consistency (0.00% success diff, 0.000000 m pos diff).
  2. BC policy strictly beats random baseline on both task families.

Usage:
    python scripts/09_smoke_eval.py --workers 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vla_loop import eval_harness, push_task  # noqa: E402


def _dual_check(eps1: list[dict[str, Any]], eps2: list[dict[str, Any]]) -> dict[str, Any]:
    agree = sum(1 for a, b in zip(eps1, eps2) if a["success"] == b["success"])
    max_pos_diff = max(
        float(np.linalg.norm(np.asarray(a["final_cube_pos"]) - np.asarray(b["final_cube_pos"])))
        for a, b in zip(eps1, eps2)
    )
    ok1 = sum(1 for e in eps1 if e["success"])
    ok2 = sum(1 for e in eps2 if e["success"])
    return {
        "n_seeds": len(eps1),
        "run1_pct": round(100.0 * ok1 / max(1, len(eps1)), 2),
        "run2_pct": round(100.0 * ok2 / max(1, len(eps2)), 2),
        "abs_diff_pct": round(abs(100.0 * (ok1 - ok2) / max(1, len(eps1))), 4),
        "agreement_rate": round(agree / max(1, len(eps1)), 6),
        "max_pos_diff_m": round(max_pos_diff, 8),
        "exact_match": (agree == len(eps1)) and (max_pos_diff <= 1e-6),
    }


def run_smoke(n_seeds: int = 4, workers: int = 2) -> dict[str, Any]:
    t0 = time.perf_counter()
    workers = max(1, min(int(workers), 4))

    pick_ckpt = REPO_ROOT / "outputs" / "checkpoints" / "bc_v2_aligned_chunk8" / "policy.pt"
    push_ckpt = REPO_ROOT / "outputs" / "checkpoints" / "bc_push_chunk8" / "policy.pt"
    if not pick_ckpt.is_file():
        raise FileNotFoundError(f"Missing pick_place checkpoint: {pick_ckpt}")
    if not push_ckpt.is_file():
        raise FileNotFoundError(f"Missing push_cube checkpoint: {push_ckpt}")

    # Task 1: pick_place_lowdim (first n_seeds of T1_id_standard: 9000..)
    pick_cases = eval_harness.build_fixed_eval_suite()[:n_seeds]
    p_rand_s, _ = eval_harness.run_eval_suite(
        pick_cases, policy_name="smoke_pick_rand", policy_kind="random", workers=workers,
    )
    p_r1_s, p_r1_e = eval_harness.run_eval_suite(
        pick_cases, policy_name="smoke_pick_bc_r1", policy_kind="bc", ckpt_path=pick_ckpt,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=workers,
    )
    p_r2_s, p_r2_e = eval_harness.run_eval_suite(
        pick_cases, policy_name="smoke_pick_bc_r2", policy_kind="bc", ckpt_path=pick_ckpt,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=workers,
    )
    pick_dual = _dual_check(p_r1_e, p_r2_e)

    # Task 2: push_cube_lowdim (first n_seeds of P1_id_standard: 9500..)
    push_cases = push_task.build_push_eval_suite()[:n_seeds]
    u_rand_s, _ = push_task.eval_push_suite(
        push_cases, policy_name="smoke_push_rand", policy_kind="random", workers=workers,
    )
    u_r1_s, u_r1_e = push_task.eval_push_suite(
        push_cases, policy_name="smoke_push_bc_r1", policy_kind="bc", ckpt_path=push_ckpt,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=workers,
    )
    u_r2_s, u_r2_e = push_task.eval_push_suite(
        push_cases, policy_name="smoke_push_bc_r2", policy_kind="bc", ckpt_path=push_ckpt,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=workers,
    )
    push_dual = _dual_check(u_r1_e, u_r2_e)

    report = {
        "n_seeds_per_task": n_seeds,
        "workers": workers,
        "wall_s": round(time.perf_counter() - t0, 2),
        "pick_place_lowdim": {
            "random_pct": p_rand_s["overall"]["success_pct"],
            "bc_pct": p_r1_s["overall"]["success_pct"],
            "dual_run": pick_dual,
        },
        "push_cube_lowdim": {
            "random_pct": u_rand_s["overall"]["success_pct"],
            "bc_pct": u_r1_s["overall"]["success_pct"],
            "dual_run": push_dual,
        },
    }
    report["passed"] = bool(
        pick_dual["exact_match"]
        and push_dual["exact_match"]
        and p_r1_s["overall"]["success_pct"] > p_rand_s["overall"]["success_pct"]
        and u_r1_s["overall"]["success_pct"] > u_rand_s["overall"]["success_pct"]
    )
    return report


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Fast cross-task deterministic smoke evaluation.")
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = run_smoke(n_seeds=args.n_seeds, workers=args.workers)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
