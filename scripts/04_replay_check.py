"""Milestone 1c — open-loop action replay verification against Project D manifest.

Replays recorded 8-D actions from episodes in `manifests/latest.json` using the
shared deterministic reset protocol, proving zero simulator-state cheating.

Usage:
    python scripts/04_replay_check.py --limit 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402

from vla_loop import control, manifest, scene  # noqa: E402
from vla_loop.paths import RAW_DIR, REPO_ROOT  # noqa: E402


def replay_episode(ep_dir: Path) -> dict:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    steps = [
        json.loads(ln)
        for ln in (ep_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    model = mujoco.MjModel.from_xml_string(meta["scene_xml"])
    model.opt.timestep = float(meta["sim"]["physics_dt"])
    data = mujoco.MjData(model)
    ids = scene.named_indices(model)
    decimation = int(meta["sim"]["decimation"])

    control.reset_to_ready(model, data, ids)

    max_qpos_err = 0.0
    max_cube_err = 0.0
    max_ee_err = 0.0
    for row in steps:
        # Compare pre-step observation s_k (matches causal recording)
        max_qpos_err = max(max_qpos_err, float(np.max(np.abs(data.qpos[:7] - np.asarray(row["qpos"][:7])))))
        max_cube_err = max(max_cube_err, float(np.linalg.norm(data.xpos[ids["cube_body_id"]] - np.asarray(row["cube_pos"]))))
        max_ee_err = max(max_ee_err, float(np.linalg.norm(data.xpos[ids["hand_body_id"]] - np.asarray(row["ee_pos"]))))

        act = np.asarray(row["action"], dtype=float)
        data.ctrl[:7] = act[:7]
        data.ctrl[ids["gripper_actuator_id"]] = (1.0 - act[7]) * 255.0
        for _ in range(decimation):
            mujoco.mj_step(model, data)

    cube_pf = data.xpos[ids["cube_body_id"]].copy()
    target_xy = np.asarray(meta["objects"]["target"]["xy"], dtype=float)
    dist_xy = float(np.linalg.norm(cube_pf[:2] - target_xy))
    released = scene.gripper_opening(data, ids) > 0.03
    tol = float(meta["success_criteria"]["pos_tolerance_m"])
    max_z = float(meta["success_criteria"]["max_cube_z_m"])
    replay_success = dist_xy <= tol and float(cube_pf[2]) <= max_z and released

    return {
        "episode_id": meta["episode_id"],
        "replay_success": bool(replay_success),
        "final_dist_xy_m": round(dist_xy, 4),
        "max_qpos_err_rad": round(max_qpos_err, 6),
        "max_ee_err_m": round(max_ee_err, 6),
        "max_cube_err_m": round(max_cube_err, 6),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Verify open-loop replay of manifest episodes.")
    ap.add_argument("--episodes", type=Path, default=RAW_DIR / "episodes")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "qc")
    ap.add_argument("--limit", type=int, default=10, help="Number of manifest episodes to replay (0 = all).")
    args = ap.parse_args(argv)

    mf = manifest.load_latest_manifest()
    ep_ids = [e["episode_id"] for e in mf["kept_episodes"]]
    if args.limit > 0:
        ep_ids = ep_ids[: args.limit]

    results = [replay_episode(args.episodes / eid) for eid in ep_ids]
    n_ok = sum(1 for r in results if r["replay_success"])
    report = {
        "manifest_version": mf["version"],
        "content_digest": mf["content_digest"],
        "n_replayed": len(results),
        "n_replay_success": n_ok,
        "replay_success_rate": round(n_ok / max(1, len(results)), 6),
        "max_qpos_err_rad": max((r["max_qpos_err_rad"] for r in results), default=0.0),
        "max_ee_err_m": max((r["max_ee_err_m"] for r in results), default=0.0),
        "max_cube_err_m": max((r["max_cube_err_m"] for r in results), default=0.0),
        "episodes": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if n_ok == len(results) and len(results) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
