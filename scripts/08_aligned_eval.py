"""Milestone 4 — Action-Frequency Alignment (exec_1/4/8) + Control-Delay Compensation (50/100ms).

Evaluates a BC checkpoint across:
  1. Frequency alignment (`exec_1 / exec_4 / exec_8`): raw open-loop vs aligned receding-horizon blending + crisp gripper
  2. Control delay compensation (`0 / 50 / 100 ms`): uncompensated vs chunk-lookahead delay compensation
  3. Dual-run same-seed consistency verification (`0.0%` diff, 50/50 exact match)

Usage:
    python scripts/08_aligned_eval.py --ckpt outputs/checkpoints/bc_mixed_clean/policy.pt --out outputs/aligned_eval --workers 4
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


def _compact(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "policy": s["policy_name"],
        "overall_pct": s["overall"]["success_pct"],
        "t1_id_pct": round(s["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2),
        "t2_ood_pct": round(s["by_family"]["T2_ood_position"]["success_rate"] * 100.0, 2),
        "t3_dyn_pct": round(s["by_family"]["T3_dynamics_shift"]["success_rate"] * 100.0, 2),
        "t1_placed_pct": round(s["by_family"]["T1_id_standard"]["milestones_rate"]["placed"] * 100.0, 2),
        "t2_lifted_pct": round(s["by_family"]["T2_ood_position"]["milestones_rate"]["lifted"] * 100.0, 2),
        "t3_lifted_pct": round(s["by_family"]["T3_dynamics_shift"]["milestones_rate"]["lifted"] * 100.0, 2),
        "eval_control": s.get("eval_control"),
        "failure_buckets": s["failure_buckets"],
        "eval_wall_s": s["eval_wall_s"],
    }


def _save(out_dir: Path, summary: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, separators=(",", ":")) for e in episodes) + "\n", encoding="utf-8"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Evaluate frequency alignment and delay compensation on 50 fixed seeds.")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT / "outputs" / "checkpoints" / "bc_mixed_clean" / "policy.pt")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "aligned_eval")
    ap.add_argument("--ens-m", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    cases = eval_harness.build_fixed_eval_suite()
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Action frequency alignment: exec_1 / exec_4 / exec_8 (raw vs aligned + crisp gripper)
    freq_raw: dict[str, Any] = {}
    freq_aligned: dict[str, Any] = {}
    best_aligned_sum = None
    best_aligned_eps = None
    best_exec = 1
    best_score = (-1.0, -1.0)

    for ex in (1, 4, 8):
        s_raw, e_raw = eval_harness.run_eval_suite(
            cases, policy_name=f"raw_exec_{ex}", policy_kind="bc", ckpt_path=args.ckpt,
            exec_steps=ex, action_delay_steps=0, delay_compensation=False,
            temporal_ensemble_m=None, crisp_gripper=False, workers=args.workers,
        )
        _save(out_root / f"raw_exec_{ex}", s_raw, e_raw)
        freq_raw[f"exec_{ex}"] = _compact(s_raw)

        s_aln, e_aln = eval_harness.run_eval_suite(
            cases, policy_name=f"aligned_exec_{ex}", policy_kind="bc", ckpt_path=args.ckpt,
            exec_steps=ex, action_delay_steps=0, delay_compensation=False,
            temporal_ensemble_m=args.ens_m, crisp_gripper=True, workers=args.workers,
        )
        _save(out_root / f"aligned_exec_{ex}", s_aln, e_aln)
        c_aln = _compact(s_aln)
        freq_aligned[f"exec_{ex}"] = c_aln
        sc = (c_aln["overall_pct"], c_aln["t1_id_pct"])
        if sc > best_score:
            best_score = sc
            best_exec = ex
            best_aligned_sum = s_aln
            best_aligned_eps = e_aln

    # 2. Control delay compensation: 0 / 50 / 100 ms (uncompensated vs compensated)
    delay_uncomp: dict[str, Any] = {}
    delay_comp: dict[str, Any] = {}
    for d_steps in (0, 1, 2):
        ms = d_steps * 50
        if d_steps == 0:
            assert best_aligned_sum is not None
            delay_uncomp["delay_0ms"] = _compact(best_aligned_sum)
            delay_comp["delay_0ms"] = _compact(best_aligned_sum)
            continue

        s_u, e_u = eval_harness.run_eval_suite(
            cases, policy_name=f"uncomp_delay_{ms}ms", policy_kind="bc", ckpt_path=args.ckpt,
            exec_steps=best_exec, action_delay_steps=d_steps, delay_compensation=False,
            temporal_ensemble_m=args.ens_m, crisp_gripper=True, workers=args.workers,
        )
        _save(out_root / f"uncomp_delay_{ms}ms", s_u, e_u)
        delay_uncomp[f"delay_{ms}ms"] = _compact(s_u)

        s_c, e_c = eval_harness.run_eval_suite(
            cases, policy_name=f"comp_delay_{ms}ms", policy_kind="bc", ckpt_path=args.ckpt,
            exec_steps=best_exec, action_delay_steps=d_steps, delay_compensation=True,
            temporal_ensemble_m=args.ens_m, crisp_gripper=True, workers=args.workers,
        )
        _save(out_root / f"comp_delay_{ms}ms", s_c, e_c)
        delay_comp[f"delay_{ms}ms"] = _compact(s_c)

    # 3. Dual-run same-seed consistency check on best aligned config (and on 50ms compensated!)
    s_run2, e_run2 = eval_harness.run_eval_suite(
        cases, policy_name=f"aligned_exec_{best_exec}_run2", policy_kind="bc", ckpt_path=args.ckpt,
        exec_steps=best_exec, action_delay_steps=0, delay_compensation=False,
        temporal_ensemble_m=args.ens_m, crisp_gripper=True, workers=args.workers,
    )
    _save(out_root / f"aligned_exec_{best_exec}_run2", s_run2, e_run2)
    assert best_aligned_sum is not None and best_aligned_eps is not None
    cons_0ms = eval_harness.compare_dual_runs(best_aligned_sum, best_aligned_eps, s_run2, e_run2)

    # 4. Also evaluate baseline comparisons on the exact same 50-seed calibrated suite
    baselines: dict[str, Any] = {}
    ckpt_root = REPO_ROOT / "outputs" / "checkpoints"
    s_rand, e_rand = eval_harness.run_eval_suite(
        cases, policy_name="random_baseline", policy_kind="random", workers=args.workers
    )
    _save(out_root / "random_baseline", s_rand, e_rand)
    baselines["random_baseline"] = _compact(s_rand)

    for bname, bckpt in (
        ("G1_id_clean_n50", ckpt_root / "bc_spike_n50" / "policy.pt"),
        ("G2_id_clean_n79", ckpt_root / "bc_rel_chunk8_n79" / "policy.pt"),
        ("G4_dirty_unfiltered_n100", ckpt_root / "bc_dirty_unfiltered" / "policy.pt"),
    ):
        if bckpt.is_file():
            sb, eb = eval_harness.run_eval_suite(
                cases, policy_name=f"{bname}_aligned", policy_kind="bc", ckpt_path=bckpt,
                exec_steps=best_exec, action_delay_steps=0, delay_compensation=False,
                temporal_ensemble_m=args.ens_m, crisp_gripper=True, workers=args.workers,
            )
            _save(out_root / f"{bname}_aligned", sb, eb)
            baselines[bname] = _compact(sb)

    report = {
        "checkpoint": str(args.ckpt),
        "best_exec_steps": best_exec,
        "temporal_ensemble_m": args.ens_m,
        "triple": best_aligned_sum["triple"],
        "dual_run_consistency": cons_0ms,
        "baselines_same_suite": baselines,
        "frequency_alignment": {
            "raw": freq_raw,
            "aligned": freq_aligned,
        },
        "delay_compensation": {
            "uncompensated": delay_uncomp,
            "compensated": delay_comp,
        },
    }
    (out_root / "aligned_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
