"""Second Task Family (`push_cube_lowdim`) end-to-end pipeline: collect -> D QC+manifest -> BC train -> 50-seed eval.

Proves the exact same low-dim BC + Project D manifest + frequency alignment + delay
compensation methodology transfers cleanly to a second contact-rich tabletop task.

Usage:
    python scripts/08b_push_pipeline.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vla_loop import bc, eval_harness, push_task  # noqa: E402
from vla_loop.paths import RAW_DIR  # noqa: E402


def _save(out_dir: Path, summary: dict[str, Any], eps: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, separators=(",", ":")) for e in eps) + "\n", encoding="utf-8"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="End-to-end push_cube task family pipeline.")
    ap.add_argument("--n-id", type=int, default=80)
    ap.add_argument("--n-dr", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args(argv)

    ep_root = RAW_DIR / "episodes_push"
    cfg_path = REPO_ROOT / "configs" / "data_pipeline_push.json"
    qc_dir = REPO_ROOT / "outputs" / "qc_push"
    ckpt_dir = REPO_ROOT / "outputs" / "checkpoints" / "bc_push_chunk8"
    eval_dir = REPO_ROOT / "outputs" / "eval_push"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect 80 ID + 80 DR push_cube demonstrations (<= 4 cores)
    collect_summary = None
    if not args.skip_collect:
        collect_summary = push_task.collect_push_dataset(
            args.n_id, args.n_dr, ep_root, seed_id=5000, seed_dr=6000, workers=args.workers
        )
        print("COLLECT:", json.dumps(collect_summary), flush=True)

    # 2. Run Project D QC + dedup + rde.manifest/1 + rerun verify
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "03_data_pipeline.py"),
            "--episodes", str(ep_root),
            "--config", str(cfg_path),
            "--report-dir", str(qc_dir),
            "--workers", str(args.workers),
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    qc_report = json.loads(proc.stdout)
    mf_path = Path(qc_report["manifest_path"])
    print("MANIFEST:", qc_report["manifest_version"], "kept=", qc_report["counts"]["kept"], "verify=", qc_report["rerun_verify"]["identical"], flush=True)

    # 3. Train identical 118K MLP BC policy in a clean subprocess (zero architecture changes, avoids OpenMP contention)
    train_summary = None
    if not args.skip_train:
        t_env = dict(**__import__("os").environ)
        t_threads = str(min(4, args.workers))
        t_env["OMP_NUM_THREADS"] = t_threads
        t_env["OPENBLAS_NUM_THREADS"] = t_threads
        t_env["MKL_NUM_THREADS"] = t_threads
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "05_train_bc.py"),
                "--name", "bc_push_chunk8",
                "--manifest", str(mf_path),
                "--episodes", str(ep_root),
                "--chunk-len", "8",
                "--epochs", str(args.epochs),
                "--seed", "42",
                "--threads", t_threads,
            ],
            env=t_env,
            check=True,
        )
        train_summary = json.loads((ckpt_dir / "train_summary.json").read_text(encoding="utf-8"))
        print("TRAIN:", train_summary["final_metrics"], "wall_s=", train_summary["train_wall_s"], flush=True)
    elif (ckpt_dir / "train_summary.json").is_file():
        train_summary = json.loads((ckpt_dir / "train_summary.json").read_text(encoding="utf-8"))

    ckpt_path = ckpt_dir / "policy.pt"
    cases = push_task.build_push_eval_suite()

    # 4. Fixed 50-seed evaluation: random baseline + aligned exec_1 (x2 dual-run) + raw exec_1 + delay 100ms uncomp vs comp
    s_rand, e_rand = push_task.eval_push_suite(
        cases, policy_name="push_random_baseline", policy_kind="random", workers=args.workers
    )
    _save(eval_dir / "random_baseline", s_rand, e_rand)

    s_raw1, e_raw1 = push_task.eval_push_suite(
        cases, policy_name="push_raw_exec_1", policy_kind="bc", ckpt_path=ckpt_path,
        exec_steps=1, temporal_ensemble_m=None, crisp_gripper=False, workers=args.workers,
    )
    _save(eval_dir / "raw_exec_1", s_raw1, e_raw1)

    s_aln1, e_aln1 = push_task.eval_push_suite(
        cases, policy_name="push_aligned_exec_1_run1", policy_kind="bc", ckpt_path=ckpt_path,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=args.workers,
    )
    s_aln2, e_aln2 = push_task.eval_push_suite(
        cases, policy_name="push_aligned_exec_1_run2", policy_kind="bc", ckpt_path=ckpt_path,
        exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True, workers=args.workers,
    )
    _save(eval_dir / "aligned_exec_1_run1", s_aln1, e_aln1)
    _save(eval_dir / "aligned_exec_1_run2", s_aln2, e_aln2)

    # Dual-run same-seed consistency
    agree = sum(1 for a, b in zip(e_aln1, e_aln2) if a["success"] == b["success"])
    max_pos_diff = max(
        float(np.linalg.norm(np.asarray(a["final_cube_pos"]) - np.asarray(b["final_cube_pos"])))
        for a, b in zip(e_aln1, e_aln2)
    )
    dual_cons = {
        "n_seeds": len(cases),
        "run1_overall_pct": s_aln1["overall"]["success_pct"],
        "run2_overall_pct": s_aln2["overall"]["success_pct"],
        "overall_abs_diff_pct": round(abs(s_aln1["overall"]["success_pct"] - s_aln2["overall"]["success_pct"]), 4),
        "per_seed_agreement_rate": round(agree / len(cases), 6),
        "max_final_cube_pos_diff_m": round(max_pos_diff, 8),
        "strict_exact_match": (agree == len(cases)) and (max_pos_diff <= 1e-6),
    }

    s_d100_u, e_d100_u = push_task.eval_push_suite(
        cases, policy_name="push_uncomp_delay_100ms", policy_kind="bc", ckpt_path=ckpt_path,
        exec_steps=1, action_delay_steps=2, delay_compensation=False,
        temporal_ensemble_m=0.05, crisp_gripper=True, workers=args.workers,
    )
    s_d100_c, e_d100_c = push_task.eval_push_suite(
        cases, policy_name="push_comp_delay_100ms", policy_kind="bc", ckpt_path=ckpt_path,
        exec_steps=1, action_delay_steps=2, delay_compensation=True,
        temporal_ensemble_m=0.05, crisp_gripper=True, workers=args.workers,
    )
    _save(eval_dir / "uncomp_delay_100ms", s_d100_u, e_d100_u)
    _save(eval_dir / "comp_delay_100ms", s_d100_c, e_d100_c)

    report = {
        "task": "push_cube_lowdim",
        "triple": {
            "hardware": "WSL2 Ubuntu CPU-only (12 logical cores, 9 GB RAM, no GPU)",
            "concurrency": f"workers={args.workers} (capped <= 4 cores)",
            "input_distribution": "50 fixed unseen push seeds: P1_id_standard(20) + P2_ood_position(15) + P3_dynamics_shift(15)",
        },
        "collect": collect_summary,
        "manifest": {
            "version": qc_report["manifest_version"],
            "content_digest": qc_report["content_digest"],
            "counts": qc_report["counts"],
            "rerun_verify": qc_report["rerun_verify"],
        },
        "train": {
            "n_params": train_summary["n_params"] if train_summary else None,
            "train_wall_s": train_summary["train_wall_s"] if train_summary else None,
            "final_metrics": train_summary["final_metrics"] if train_summary else None,
        },
        "dual_run_consistency": dual_cons,
        "results": {
            "random_baseline": s_rand,
            "raw_exec_1": s_raw1,
            "aligned_exec_1": s_aln1,
            "uncomp_delay_100ms": s_d100_u,
            "comp_delay_100ms": s_d100_c,
        },
    }
    (eval_dir / "push_eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "dual_run_consistency": dual_cons,
        "random_pct": s_rand["overall"]["success_pct"],
        "raw_exec_1_pct": s_raw1["overall"]["success_pct"],
        "aligned_exec_1_pct": s_aln1["overall"]["success_pct"],
        "by_family": {k: v["success_pct"] for k, v in s_aln1["by_family"].items()},
        "uncomp_delay_100ms_pct": s_d100_u["overall"]["success_pct"],
        "comp_delay_100ms_pct": s_d100_c["overall"]["success_pct"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
