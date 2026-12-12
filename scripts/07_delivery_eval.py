"""Delivery Sprint Evaluation Suite (<= 4 CPU cores).

Produces complete, reproducible evidence for:
  1. 4-group Data-Ratio Ablation (G1 ID-50, G2 ID-79, G3 ID+DR Mixed Clean, G4 Unfiltered Dirty)
  2. 5-Category Causal Failure Attribution:
       - 观测不足 (obs_mode: 23-D absolute vs 38-D relative+prev_action)
       - 动作频率 (replan frequency sweep: 20 Hz / 10 Hz / 5 Hz / 2.5 Hz)
       - 分布外   (T1_id_standard vs T2_ood_position vs T3_dynamics_shift, G2 vs G3)
       - 数据质量 (G2 clean 79 vs G4 79 clean + 21 unfiltered dirty bypassing D QC)
       - 控制延迟 (action delay sweep: 0 ms / 50 ms / 100 ms / 200 ms)
  3. Dual-run same-seed consistency verification on the best model (G3 at optimal exec_steps).

Usage:
    python scripts/07_delivery_eval.py --workers 4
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


def _save(out_dir: Path, summary: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, separators=(",", ":")) for e in episodes) + "\n", encoding="utf-8"
    )


def _compact(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "policy": s["policy_name"],
        "overall_pct": s["overall"]["success_pct"],
        "t1_id_pct": round(s["by_family"]["T1_id_standard"]["success_rate"] * 100.0, 2),
        "t2_ood_pct": round(s["by_family"]["T2_ood_position"]["success_rate"] * 100.0, 2),
        "t3_dyn_pct": round(s["by_family"]["T3_dynamics_shift"]["success_rate"] * 100.0, 2),
        "t1_placed_pct": round(s["by_family"]["T1_id_standard"]["milestones_rate"]["placed"] * 100.0, 2),
        "t1_lifted_pct": round(s["by_family"]["T1_id_standard"]["milestones_rate"]["lifted"] * 100.0, 2),
        "eval_control": s.get("eval_control"),
        "failure_buckets": s["failure_buckets"],
        "eval_wall_s": s["eval_wall_s"],
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run full delivery sprint eval matrix (<= 4 cores).")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "delivery_eval")
    args = ap.parse_args(argv)

    cases = eval_harness.build_fixed_eval_suite()
    ckpt_root = REPO_ROOT / "outputs" / "checkpoints"
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    p_g1 = ckpt_root / "bc_spike_n50" / "policy.pt"
    p_g2 = ckpt_root / "bc_rel_chunk8_n79" / "policy.pt"
    p_g3 = ckpt_root / "bc_mixed_clean" / "policy.pt"
    p_g4 = ckpt_root / "bc_dirty_unfiltered" / "policy.pt"
    p_abs = ckpt_root / "bc_abs_step1_n79" / "policy.pt"

    # 1. Replan frequency & temporal ensembling sweep on G3
    freq_results: dict[str, dict[str, Any]] = {}
    best_cfg_key = "exec_4"
    best_exec = 4
    best_ens_m: float | None = None
    best_score = (-1.0, -1.0)
    best_g3_sum = None
    best_g3_eps = None
    sweep_specs: list[tuple[str, int, float | None]] = [
        ("exec_1", 1, None),
        ("exec_2", 2, None),
        ("exec_4", 4, None),
        ("exec_6", 6, None),
        ("exec_8", 8, None),
        ("temporal_ens_m0.05", 1, 0.05),
        ("temporal_ens_m0.30", 1, 0.30),
    ]
    for key, ex_steps, ens_m in sweep_specs:
        label = f"g3_replan_{key}"
        s, eps = eval_harness.run_eval_suite(
            cases, policy_name=label, policy_kind="bc", ckpt_path=p_g3,
            exec_steps=ex_steps, action_delay_steps=0, temporal_ensemble_m=ens_m, workers=args.workers,
        )
        _save(out_root / label, s, eps)
        c = _compact(s)
        freq_results[key] = c
        score = (c["overall_pct"], c["t1_id_pct"])
        if score > best_score:
            best_score = score
            best_cfg_key = key
            best_exec = ex_steps
            best_ens_m = ens_m
            best_g3_sum = s
            best_g3_eps = eps

    # 2. Dual-run same-seed consistency check on best G3 config
    g3_run2_sum, g3_run2_eps = eval_harness.run_eval_suite(
        cases, policy_name=f"g3_best_{best_cfg_key}_run2", policy_kind="bc", ckpt_path=p_g3,
        exec_steps=best_exec, action_delay_steps=0, temporal_ensemble_m=best_ens_m, workers=args.workers,
    )
    _save(out_root / f"g3_best_{best_cfg_key}_run2", g3_run2_sum, g3_run2_eps)
    assert best_g3_sum is not None and best_g3_eps is not None
    dual_cons = eval_harness.compare_dual_runs(best_g3_sum, best_g3_eps, g3_run2_sum, g3_run2_eps)

    # 3. 4-group Data-Ratio Ablation at identical optimal control mode (fair apples-to-apples!)
    data_ratio_results: dict[str, dict[str, Any]] = {}
    data_ratio_episodes: dict[str, list[dict[str, Any]]] = {}
    for g_key, ckpt in (
        ("G1_id_clean_n50", p_g1),
        ("G2_id_clean_n79", p_g2),
        ("G3_mixed_clean", p_g3),
        ("G4_dirty_unfiltered_n100", p_g4),
    ):
        if g_key == "G3_mixed_clean":
            s, eps = best_g3_sum, best_g3_eps
        else:
            s, eps = eval_harness.run_eval_suite(
                cases, policy_name=f"{g_key}_{best_cfg_key}", policy_kind="bc", ckpt_path=ckpt,
                exec_steps=best_exec, action_delay_steps=0, temporal_ensemble_m=best_ens_m, workers=args.workers,
            )
            _save(out_root / f"{g_key}_{best_cfg_key}", s, eps)
        data_ratio_results[g_key] = _compact(s)
        data_ratio_episodes[g_key] = eps

    # Also include Random Baseline and Observation-Deficient Ablation
    rand_sum, rand_eps = eval_harness.run_eval_suite(
        cases, policy_name="random_baseline", policy_kind="random", workers=args.workers
    )
    _save(out_root / "random_baseline", rand_sum, rand_eps)

    abs_sum, abs_eps = eval_harness.run_eval_suite(
        cases, policy_name="obs_deficient_abs_step1", policy_kind="bc", ckpt_path=p_abs,
        exec_steps=1, action_delay_steps=0, workers=args.workers,
    )
    _save(out_root / "obs_deficient_abs_step1", abs_sum, abs_eps)

    # 4. Control Latency Sweep on best G3 model (0 / 50 / 100 / 200 ms)
    delay_results: dict[str, dict[str, Any]] = {}
    delay_episodes: dict[str, list[dict[str, Any]]] = {}
    for d_steps in (0, 1, 2, 4):
        if d_steps == 0:
            s, eps = best_g3_sum, best_g3_eps
        else:
            label = f"g3_delay_{d_steps * 50}ms"
            s, eps = eval_harness.run_eval_suite(
                cases, policy_name=label, policy_kind="bc", ckpt_path=p_g3,
                exec_steps=best_exec, action_delay_steps=d_steps, temporal_ensemble_m=best_ens_m, workers=args.workers,
            )
            _save(out_root / label, s, eps)
        delay_results[f"delay_{d_steps * 50}ms"] = _compact(s)
        delay_episodes[f"delay_{d_steps * 50}ms"] = eps

    # Extract concrete seed-level failure examples for each of the 5 user-requested categories
    def _first_fail(eps_list: list[dict[str, Any]], fam: str | None = None) -> dict[str, Any] | None:
        for e in eps_list:
            if not e["success"] and (fam is None or e["task_family"] == fam):
                return e
        return None

    # Find a seed that SUCCEEDED at delay=0ms but FAILED at delay=100ms or 200ms
    delay_flip = None
    g3_ok_seeds = {e["seed"] for e in best_g3_eps if e["success"]}
    for d_label in ("delay_100ms", "delay_200ms", "delay_50ms"):
        for e in delay_episodes[d_label]:
            if e["seed"] in g3_ok_seeds and not e["success"]:
                delay_flip = {"delay_condition": d_label, **e}
                break
        if delay_flip:
            break

    # Find a seed that SUCCEEDED in G2 (clean) but FAILED in G4 (dirty unfiltered)
    dirty_flip = None
    g2_ok_seeds = {e["seed"] for e in data_ratio_episodes["G2_id_clean_n79"] if e["success"]}
    for e in data_ratio_episodes["G4_dirty_unfiltered_n100"]:
        if e["seed"] in g2_ok_seeds and not e["success"]:
            dirty_flip = e
            break

    # Find a seed that SUCCEEDED at best_cfg_key but FAILED at exec_1 (20 Hz naive replan)
    exec1_eps = [
        json.loads(ln)
        for ln in (out_root / "g3_replan_exec_1" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    freq_flip = None
    for e in exec1_eps:
        if e["seed"] in g3_ok_seeds and not e["success"]:
            freq_flip = e
            break

    report = {
        "triple": best_g3_sum["triple"],
        "best_control_mode": best_cfg_key,
        "best_exec_steps": best_exec,
        "best_temporal_ensemble_m": best_ens_m,
        "best_replan_hz": 20.0 if best_ens_m is not None else round(20.0 / best_exec, 2),
        "dual_run_consistency_g3_best": dual_cons,
        "random_baseline": _compact(rand_sum),
        "data_ratio_ablation": data_ratio_results,
        "replan_frequency_sweep": freq_results,
        "control_latency_sweep": delay_results,
        "obs_deficiency_ablation": _compact(abs_sum),
        "five_failure_categories_evidence": {
            "1_observation_deficiency": {
                "baseline_vs_deficient": {
                    "38D_rel_chunk8_t1_pct": data_ratio_results["G2_id_clean_n79"]["t1_id_pct"],
                    "23D_abs_step1_t1_pct": _compact(abs_sum)["t1_id_pct"],
                },
                "example": _first_fail(abs_eps, "T1_id_standard"),
            },
            "2_action_frequency": {
                "sweep": {k: {"overall_pct": v["overall_pct"], "t1_id_pct": v["t1_id_pct"]} for k, v in freq_results.items()},
                "causal_flip_seed": freq_flip,
            },
            "3_ood_generalization": {
                "g2_pure_id": {
                    "t1_id_pct": data_ratio_results["G2_id_clean_n79"]["t1_id_pct"],
                    "t2_ood_pct": data_ratio_results["G2_id_clean_n79"]["t2_ood_pct"],
                    "t3_dyn_pct": data_ratio_results["G2_id_clean_n79"]["t3_dyn_pct"],
                },
                "g3_mixed_dr": {
                    "t1_id_pct": data_ratio_results["G3_mixed_clean"]["t1_id_pct"],
                    "t2_ood_pct": data_ratio_results["G3_mixed_clean"]["t2_ood_pct"],
                    "t3_dyn_pct": data_ratio_results["G3_mixed_clean"]["t3_dyn_pct"],
                },
                "example_t2_pos": _first_fail(data_ratio_episodes["G2_id_clean_n79"], "T2_ood_position"),
                "example_t3_dyn": _first_fail(data_ratio_episodes["G2_id_clean_n79"], "T3_dynamics_shift"),
            },
            "4_data_quality": {
                "g2_clean_79_overall_pct": data_ratio_results["G2_id_clean_n79"]["overall_pct"],
                "g2_clean_79_t1_pct": data_ratio_results["G2_id_clean_n79"]["t1_id_pct"],
                "g4_dirty_100_overall_pct": data_ratio_results["G4_dirty_unfiltered_n100"]["overall_pct"],
                "g4_dirty_100_t1_pct": data_ratio_results["G4_dirty_unfiltered_n100"]["t1_id_pct"],
                "causal_flip_seed": dirty_flip,
            },
            "5_control_latency": {
                "sweep": {k: {"overall_pct": v["overall_pct"], "t1_id_pct": v["t1_id_pct"]} for k, v in delay_results.items()},
                "causal_flip_seed": delay_flip,
            },
        },
    }
    (out_root / "delivery_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "best_exec_steps": best_exec,
        "dual_run_consistency_g3_best": dual_cons,
        "data_ratio_ablation": data_ratio_results,
        "replan_frequency_sweep": freq_results,
        "control_latency_sweep": delay_results,
        "obs_deficiency_ablation": _compact(abs_sum),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
