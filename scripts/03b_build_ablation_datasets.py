"""Build G3 (ID + DR-mix clean) and G4 (unfiltered dirty) datasets + manifests.

  G1: 100% ID clean (N=50)     — first 50 kept episodes of M1 manifest
  G2: 100% ID clean (N=79)     — full M1 manifest
  G3: ~66% ID + ~34% DR clean  — 80 ID + 40 DR-mix raw episodes passed through
                                 Project D QC + dedup + rde.manifest/1 + rerun verify
  G4: 79% ID clean + 21% dirty — bypasses Project D QC gate:
                                 79 clean ID + 1 real QC-rejected episode +
                                 10 real failed collection attempts +
                                 10 corrupted episodes (action noise / temporal jitter)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vla_loop import manifest  # noqa: E402
from vla_loop.paths import RAW_DIR  # noqa: E402


def _copy_ep(src: Path, dst: Path, new_id: str) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    mp = dst / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["episode_id"] = new_id
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _corrupt_episode_actions(ep_dir: Path, rng: np.random.Generator) -> None:
    """Inject realistic uncleaned data corruption (action noise + delayed gripper + spike)."""
    sp = ep_dir / "steps.jsonl"
    rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, r in enumerate(rows):
        act = np.asarray(r["action"], dtype=float)
        # Add persistent joint bias + noise (simulates uncalibrated teleop / corrupt log)
        act[:7] += rng.normal(0.0, 0.08, size=7)
        if idx % 17 == 0:
            act[7] = float(1.0 - act[7])  # random gripper glitch
        r["action"] = [round(float(v), 6) for v in act]
    raw = ("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n").encode("utf-8")
    sp.write_bytes(raw)
    mp = ep_dir / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["files"] = {"steps_sha256": hashlib.sha256(raw).hexdigest()}
    meta["dirty_tag"] = "corrupted_action_noise_and_gripper_glitch"
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def build_g3_mixed(workers: int) -> dict:
    id_root = RAW_DIR / "episodes"
    dr_root = RAW_DIR / "episodes_dr"
    mix_root = RAW_DIR / "episodes_mixed"
    if mix_root.exists():
        shutil.rmtree(mix_root)
    mix_root.mkdir(parents=True, exist_ok=True)

    id_eps = sorted(p for p in id_root.iterdir() if p.is_dir() and p.name.startswith("ep_"))
    dr_eps = sorted(p for p in dr_root.iterdir() if p.is_dir() and p.name.startswith("ep_"))

    idx = 0
    for src in id_eps:
        idx += 1
        _copy_ep(src, mix_root / f"ep_{idx:04d}", f"ep_{idx:04d}")
    for src in dr_eps:
        idx += 1
        _copy_ep(src, mix_root / f"ep_{idx:04d}", f"ep_{idx:04d}")

    cfg_path = REPO_ROOT / "configs" / "data_pipeline_mixed.json"
    rdir = REPO_ROOT / "outputs" / "qc_mixed"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "03_data_pipeline.py"),
            "--episodes", str(mix_root),
            "--config", str(cfg_path),
            "--report-dir", str(rdir),
            "--workers", str(workers),
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(proc.stdout)
    return {
        "episodes_root": str(mix_root),
        "manifest_path": rep["manifest_path"],
        "version": rep["manifest_version"],
        "content_digest": rep["content_digest"],
        "counts": rep["counts"],
        "issue_counts": rep["issue_counts"],
        "rerun_identical": rep["rerun_verify"]["identical"],
    }


def build_g4_dirty() -> dict:
    """Construct unfiltered 100-episode dirty set (79 clean ID + 21 bad/uncleaned episodes)."""
    id_root = RAW_DIR / "episodes"
    dirty_root = RAW_DIR / "episodes_dirty"
    if dirty_root.exists():
        shutil.rmtree(dirty_root)
    dirty_root.mkdir(parents=True, exist_ok=True)

    # Load M1 clean ID manifest (79 clean episodes)
    m1_manifests = sorted((REPO_ROOT / "manifests").glob("v1-panda_pick_place_lowdim-*.json"))
    if not m1_manifests:
        raise RuntimeError("M1 manifest not found")
    m1 = json.loads(m1_manifests[0].read_text(encoding="utf-8"))
    clean_ids = [e["episode_id"] for e in m1["kept_episodes"]]

    all_entries = []
    ep_num = 0
    # 1) 79 clean ID episodes
    for cid in clean_ids:
        ep_num += 1
        eid = f"ep_{ep_num:04d}"
        dst = dirty_root / eid
        _copy_ep(id_root / cid, dst, eid)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        all_entries.append({
            "episode_id": eid,
            "seed": meta.get("seed"),
            "n_steps": meta.get("n_steps"),
            "steps_sha256": meta["files"]["steps_sha256"],
            "source_kind": "id_clean",
        })

    # 2) 1 real QC-rejected episode (CUBE_TELEPORT) from M1
    all_raw_ids = sorted(p.name for p in id_root.iterdir() if p.is_dir() and p.name.startswith("ep_"))
    qc_rej_ids = [eid for eid in all_raw_ids if eid not in set(clean_ids)]
    for rid in qc_rej_ids[:1]:
        ep_num += 1
        eid = f"ep_{ep_num:04d}"
        dst = dirty_root / eid
        _copy_ep(id_root / rid, dst, eid)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        all_entries.append({
            "episode_id": eid,
            "seed": meta.get("seed"),
            "n_steps": meta.get("n_steps"),
            "steps_sha256": meta["files"]["steps_sha256"],
            "source_kind": "dirty_real_qc_rejected",
        })

    # 3) 10 real failed collection attempts (with >= 40 steps so they have trajectories)
    failed_dir = id_root / "failed"
    fail_candidates = sorted(p for p in failed_dir.iterdir() if p.is_dir()) if failed_dir.is_dir() else []
    added_failed = 0
    for fdir in fail_candidates:
        if added_failed >= 10:
            break
        mp = fdir / "meta.json"
        if not mp.is_file():
            continue
        meta_check = json.loads(mp.read_text(encoding="utf-8"))
        if int(meta_check.get("n_steps", 0)) < 40:
            continue
        ep_num += 1
        eid = f"ep_{ep_num:04d}"
        dst = dirty_root / eid
        _copy_ep(fdir, dst, eid)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        all_entries.append({
            "episode_id": eid,
            "seed": meta.get("seed"),
            "n_steps": meta.get("n_steps"),
            "steps_sha256": meta["files"]["steps_sha256"],
            "source_kind": "dirty_real_failed_attempt",
        })
        added_failed += 1

    # 4) 10 corrupted episodes (action noise + gripper glitches)
    rng = np.random.default_rng(20261212)
    for k in range(10):
        ep_num += 1
        eid = f"ep_{ep_num:04d}"
        dst = dirty_root / eid
        _copy_ep(id_root / clean_ids[k], dst, eid)
        _corrupt_episode_actions(dst, rng)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        all_entries.append({
            "episode_id": eid,
            "seed": meta.get("seed"),
            "n_steps": meta.get("n_steps"),
            "steps_sha256": meta["files"]["steps_sha256"],
            "source_kind": "dirty_corrupted_actions",
        })

    n_clean = sum(1 for e in all_entries if e["source_kind"] == "id_clean")
    n_dirty = len(all_entries) - n_clean
    dirty_mf = {
        "schema": "rde.manifest/1",
        "version": f"v1-panda_pick_place_dirty_unfiltered-{manifest.digest(all_entries)[:10]}",
        "qc_bypassed": True,
        "dataset": {
            "name": "panda_pick_place_dirty_unfiltered",
            "episodes_root": "episodes_dirty",
            "composition": f"{n_clean} clean ID + {n_dirty} unfiltered dirty ({round(100*n_dirty/len(all_entries), 1)}% dirty)",
        },
        "counts": {
            "input": len(all_entries),
            "clean_id": n_clean,
            "dirty_unfiltered": n_dirty,
            "kept": len(all_entries),
        },
        "kept_episodes": all_entries,
        "content_digest": manifest.digest(all_entries),
    }
    mf_path = REPO_ROOT / "manifests" / "ablation_g4_dirty_unfiltered.json"
    mf_path.write_text(json.dumps(dirty_mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "episodes_root": str(dirty_root),
        "manifest_path": str(mf_path),
        "version": dirty_mf["version"],
        "counts": dirty_mf["counts"],
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Build G3 mixed clean and G4 unfiltered dirty ablation datasets.")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    g3 = build_g3_mixed(workers=args.workers)
    g4 = build_g4_dirty()
    summary = {"G3_mixed_clean": g3, "G4_dirty_unfiltered": g4}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
