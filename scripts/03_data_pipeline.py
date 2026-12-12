"""Milestone 1b — integrated data quality + dedup + Project D versioned manifest pipeline.

Strict serial funnel (Project D contract):
    raw_episodes -> Stage 1 hard QC (vla_loop.qc)
                 -> Stage 2 deterministic dedup (vla_loop.dedup)
                 -> Stage 3 content-addressed manifest (vla_loop.manifest, schema rde.manifest/1)

Usage:
    python scripts/03_data_pipeline.py --episodes data/raw/episodes --config configs/data_pipeline.json --workers 4 --self-test --verify
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_loop import dedup, manifest, qc  # noqa: E402
from vla_loop.paths import RAW_DIR, REPO_ROOT, serialized_path  # noqa: E402

MAX_WORKERS_CAP = 4


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _inspect_one(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    ep_str, thr_dict = args
    thr = qc.QCThresholds.from_dict(thr_dict)
    return qc.inspect_episode(Path(ep_str), thr)


def run_pipeline(
    episodes_root: Path,
    cfg_path: Path,
    *,
    workers: int = 4,
    write_outputs: bool = True,
    manifests_dir: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    workers = max(1, min(int(workers), MAX_WORKERS_CAP))
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_sha = manifest.digest(cfg_raw)
    thr = qc.QCThresholds.from_dict(cfg_raw["qc"])
    thr_dict = cfg_raw["qc"]

    ep_dirs = sorted(
        p for p in episodes_root.iterdir()
        if p.is_dir() and p.name.startswith("ep_")
    )
    t0_qc = time.perf_counter()
    jobs = [(str(d), thr_dict) for d in ep_dirs]
    if workers == 1 or len(jobs) <= 1:
        _worker_init()
        qc_results = [_inspect_one(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            initializer=_worker_init,
        ) as ex:
            qc_results = list(ex.map(_inspect_one, jobs))
    qc_results.sort(key=lambda r: r["episode_id"])
    t_qc = round(time.perf_counter() - t0_qc, 4)

    rejected: dict[str, list[str]] = {}
    qc_passed_records: list[dict[str, Any]] = []
    issue_counts: dict[str, int] = {}

    for r in qc_results:
        eid = r["episode_id"]
        if r["passed"]:
            qc_passed_records.append({
                "episode_id": eid,
                "seed": r["seed"],
                "n_steps": r["metrics"]["n_steps"],
                "steps_sha256": r["metrics"]["steps_sha256"],
                "action_array": r["action_array"],
                "metrics": r["metrics"],
            })
        else:
            codes = r.get("reason_codes") or ["QC_FAILED"]
            rejected[eid] = codes
            for c in codes:
                issue_counts[c] = issue_counts.get(c, 0) + 1

    # Stage 2: deterministic dedup on QC-passed episodes only (strict serial funnel)
    t0_dd = time.perf_counter()
    dd_cfg = cfg_raw["dedup"]
    dd_res = dedup.dedup_episodes(
        qc_passed_records,
        exact=bool(dd_cfg.get("exact", True)),
        traj_jaccard=dd_cfg.get("traj_jaccard", 0.90),
        shingle_len=int(dd_cfg.get("shingle_len", 5)),
        quant_bins=int(dd_cfg.get("quant_bins", 32)),
        num_perm=int(dd_cfg.get("num_perm", 96)),
        bands=int(dd_cfg.get("bands", 8)),
        seed=int(dd_cfg.get("seed", 20261212)),
    )
    t_dd = round(time.perf_counter() - t0_dd, 4)

    for dup_id, info in dd_res.removed.items():
        code = f"duplicate:{info.kind}"
        rejected[dup_id] = [code]
        issue_counts[code] = issue_counts.get(code, 0) + 1

    rec_by_id = {r["episode_id"]: r for r in qc_passed_records}
    kept_ids = sorted(dd_res.kept)

    # Read raw collection yield from attempts.jsonl if available
    attempts_path = episodes_root.parent / "attempts.jsonl"
    attempts_sha = None
    collection_yield = None
    if attempts_path.is_file():
        attempts_sha = manifest.file_digest(attempts_path)
        attempts = [json.loads(ln) for ln in attempts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ok_a = sum(1 for a in attempts if a.get("success"))
        collection_yield = {
            "total_attempts": len(attempts),
            "successful_episodes": ok_a,
            "failed_attempts": len(attempts) - ok_a,
            "collection_yield_rate": round(ok_a / max(1, len(attempts)), 6),
        }

    menagerie_commit = (REPO_ROOT / "configs" / "menagerie_commit.txt").read_text(encoding="utf-8").strip()
    counts = {
        "input": len(qc_results),
        "qc_passed": len(qc_passed_records),
        "after_dedup": len(kept_ids),
        "kept": len(kept_ids),
        "rejected": len(rejected),
    }
    timing = {
        "qc_wall_s": t_qc,
        "dedup_wall_s": t_dd,
        "total_wall_s": round(time.perf_counter() - t0_all, 4),
    }
    try:
        cfg_rel = cfg_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        cfg_rel = cfg_path.as_posix()

    mf = manifest.build_manifest(
        dataset={"name": cfg_raw["dataset_name"], "episodes_root": episodes_root.name},
        config={"path": cfg_rel, "sha256": cfg_sha, "effective": cfg_raw},
        counts=counts,
        kept_ids=kept_ids,
        rejected=rejected,
        records=rec_by_id,
        source_locks={
            "menagerie_commit": menagerie_commit,
            "attempts_sha256": attempts_sha,
        },
        timing=timing,
        runtime={"workers": workers, "git_commit": manifest.git_commit()},
    )

    # Aggregate statistics across kept episodes
    kept_metrics = [rec_by_id[eid]["metrics"] for eid in kept_ids]
    def _arr(k: str) -> np.ndarray:
        return np.array([m[k] for m in kept_metrics], dtype=float) if kept_metrics else np.array([], dtype=float)

    steps_a = _arr("n_steps")
    sim_err_a = _arr("dt_sim_max_abs_err_s")
    dee_a = _arr("max_dee_step_m")
    dq_a = _arr("max_dq_step_rad")
    dist_a = _arr("final_dist_xy_m")
    agg = {
        "total_steps": int(steps_a.sum()) if steps_a.size else 0,
        "steps_min_mean_max": [int(steps_a.min()), round(float(steps_a.mean()), 1), int(steps_a.max())] if steps_a.size else [],
        "dt_sim_max_abs_err_s": float(sim_err_a.max()) if sim_err_a.size else None,
        "max_dq_step_rad_worst": round(float(dq_a.max()), 5) if dq_a.size else None,
        "max_dee_step_m_worst": round(float(dee_a.max()), 5) if dee_a.size else None,
        "final_dist_xy_m_mean_max": [round(float(dist_a.mean()), 4), round(float(dist_a.max()), 4)] if dist_a.size else [],
        "qc_pass_rate": round(counts["qc_passed"] / max(1, counts["input"]), 6),
        "dedup_remove_rate": round(dd_res.stats["removed_total"] / max(1, counts["qc_passed"]), 6),
        "final_retention_rate": round(counts["kept"] / max(1, counts["input"]), 6),
    }

    report = {
        "manifest_version": mf["version"],
        "content_digest": mf["content_digest"],
        "counts": counts,
        "collection_yield": collection_yield,
        "dedup_stats": dd_res.stats,
        "issue_counts": issue_counts,
        "aggregate_metrics": agg,
        "timing": timing,
    }

    if write_outputs:
        mdir = manifests_dir or (REPO_ROOT / "manifests")
        rdir = report_dir or (REPO_ROOT / "outputs" / "qc")
        rdir.mkdir(parents=True, exist_ok=True)
        mf_path = manifest.write_manifest(mf, rejected, mdir)
        report["manifest_path"] = serialized_path(mf_path)
        (rdir / "qc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {"manifest": mf, "report": report, "qc_passed_records": qc_passed_records}


def run_dedup_self_test(sample_record: dict[str, Any], dd_cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify L1 exact and L2 trajectory-near dedup catch synthetic duplicates deterministically."""
    base_act = sample_record["action_array"]
    r_base = {
        "episode_id": "ep_0001",
        "steps_sha256": sample_record["steps_sha256"],
        "action_array": base_act,
    }
    r_exact = {
        "episode_id": "ep_0002",
        "steps_sha256": sample_record["steps_sha256"],
        "action_array": base_act.copy(),
    }
    # Tiny perturbation (<= 1e-4 rad) -> different sha256, identical quantized action tokens -> L2 catches it
    noisy = base_act.copy()
    noisy[0, 0] += 1e-4
    r_near = {
        "episode_id": "ep_0003",
        "steps_sha256": "deadbeef" * 8,
        "action_array": noisy,
    }
    res = dedup.dedup_episodes(
        [r_base, r_exact, r_near],
        exact=True,
        traj_jaccard=float(dd_cfg.get("traj_jaccard", 0.90)),
        shingle_len=int(dd_cfg.get("shingle_len", 5)),
        quant_bins=int(dd_cfg.get("quant_bins", 32)),
        num_perm=int(dd_cfg.get("num_perm", 96)),
        bands=int(dd_cfg.get("bands", 8)),
        seed=int(dd_cfg.get("seed", 20261212)),
    )
    ok_exact = ("ep_0002" in res.removed) and (res.removed["ep_0002"].kind == "exact")
    ok_near = ("ep_0003" in res.removed) and (res.removed["ep_0003"].kind == "trajectory_near")
    ok_canon = res.kept == ["ep_0001"]
    return {
        "all_caught": bool(ok_exact and ok_near and ok_canon),
        "exact_caught": ok_exact,
        "trajectory_near_caught": ok_near,
        "canonical_kept": res.kept,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run integrated QC + dedup + Project D manifest pipeline.")
    ap.add_argument("--episodes", type=Path, default=RAW_DIR / "episodes")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data_pipeline.json")
    ap.add_argument("--report-dir", type=Path, default=REPO_ROOT / "outputs" / "qc")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers (capped at 4).")
    ap.add_argument("--self-test", action="store_true", help="Run 7 QC fault-injection + 2 dedup self-tests.")
    ap.add_argument("--verify", action="store_true", help="Verify rerun byte-identical content_digest across workers=1 vs workers=4.")
    args = ap.parse_args(argv)

    out = run_pipeline(
        args.episodes,
        args.config,
        workers=args.workers,
        write_outputs=True,
        report_dir=args.report_dir,
    )
    report = out["report"]
    mf1 = out["manifest"]

    if args.self_test:
        cfg_raw = json.loads(args.config.read_text(encoding="utf-8"))
        thr = qc.QCThresholds.from_dict(cfg_raw["qc"])
        if not out["qc_passed_records"]:
            print("ERROR: no clean episode available for self-test", file=sys.stderr)
            return 2
        first_rec = out["qc_passed_records"][0]
        qc_st = qc.run_fault_injection_self_test(args.episodes / first_rec["episode_id"], thr)
        dd_st = run_dedup_self_test(first_rec, cfg_raw["dedup"])
        report["fault_injection_self_test"] = qc_st
        report["dedup_self_test"] = dd_st

    if args.verify:
        alt_workers = 1 if args.workers != 1 else 4
        out2 = run_pipeline(args.episodes, args.config, workers=alt_workers, write_outputs=False)
        mf2 = out2["manifest"]
        identical = (
            mf1["version"] == mf2["version"]
            and mf1["digests"] == mf2["digests"]
            and mf1["content_digest"] == mf2["content_digest"]
        )
        report["rerun_verify"] = {
            "workers_run1": args.workers,
            "workers_run2": alt_workers,
            "version_match": mf1["version"] == mf2["version"],
            "digests_match": mf1["digests"] == mf2["digests"],
            "content_digest_match": mf1["content_digest"] == mf2["content_digest"],
            "identical": identical,
        }

    rdir = args.report_dir
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "qc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.self_test:
        if not (report["fault_injection_self_test"]["all_caught"] and report["dedup_self_test"]["all_caught"]):
            return 2
    if args.verify and not report["rerun_verify"]["identical"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
