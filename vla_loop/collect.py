"""Low-dim state scripted pick-and-place episode collector (<= 4 CPU workers).

Usage:
    python scripts/02_collect.py --n 80 --seed 1000 --workers 4 --clean

Important: state-action causality!
At each control step k, we record the observation state s_k *before* applying the
expert action a_k and stepping MuJoCo by DECIMATION=25 physics steps. That matches
exact closed-loop BC inference: policy observes s_k -> predicts a_k -> simulator
steps to s_{k+1}.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402

from vla_loop import control, ik, scene  # noqa: E402
from vla_loop.paths import PANDA_DIR, RAW_DIR, REPO_ROOT  # noqa: E402
from vla_loop.record import EpisodeWriter  # noqa: E402

# In-distribution sampling regions (robot-base world frame, metres)
CUBE_REGION = dict(x=(0.36, 0.52), y=(-0.14, 0.16))
TARGET_REGION = dict(x=(0.46, 0.62), y=(-0.34, -0.12))
# Broader domain-randomized region for mixed-data ablation (G3 / G5)
DR_CUBE_REGION = dict(x=(0.35, 0.60), y=(-0.14, 0.24))
DR_TARGET_REGION = dict(x=(0.45, 0.62), y=(-0.40, -0.12))
MIN_GRASP_DIST, MAX_GRASP_DIST = 0.16, 0.42

SUCCESS_POS_TOL = 0.025  # metres from target centre
SUCCESS_MAX_Z = scene.TABLE_TOP_Z + scene.CUBE_HALF_SIZE + 0.012
MAX_WORKERS_CAP = 4  # Resource cap to stagger cleanly alongside Project B


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sample_task_with_dynamics(rng: np.random.Generator, mode: str = "id") -> tuple[scene.TaskConfig, float, float]:
    c_reg = DR_CUBE_REGION if mode == "dr_mix" else CUBE_REGION
    t_reg = DR_TARGET_REGION if mode == "dr_mix" else TARGET_REGION
    cx = cy = tx = ty = 0.0
    for _ in range(100):
        cx = float(rng.uniform(*c_reg["x"]))
        cy = float(rng.uniform(*c_reg["y"]))
        tx = float(rng.uniform(*t_reg["x"]))
        ty = float(rng.uniform(*t_reg["y"]))
        d = float(np.hypot(tx - cx, ty - cy))
        if MIN_GRASP_DIST <= d <= MAX_GRASP_DIST:
            break
    if mode == "dr_mix":
        mass = round(float(rng.uniform(0.04, 0.10)), 4)
        fric = round(float(rng.uniform(1.10, 2.00)), 4)
    else:
        mass = 0.08
        fric = 1.4
    return scene.TaskConfig(cube_xy=(cx, cy), target_xy=(tx, ty)), mass, fric


def sample_task(rng: np.random.Generator) -> scene.TaskConfig:
    cfg, _, _ = sample_task_with_dynamics(rng, mode="id")
    return cfg


def capture_state_action(
    data: mujoco.MjData,
    ids: dict,
    step_idx: int,
    t0_wall: float,
    action: np.ndarray,
    phase: str,
) -> control.StepRecord:
    """Capture pre-step observation s_k paired with the action a_k about to be applied."""
    hand = ids["hand_body_id"]
    hand_R = data.xmat[hand].reshape(3, 3)
    ctrl_preview = np.concatenate([action[:7], [(1.0 - action[7]) * 255.0]])
    return control.StepRecord(
        i=step_idx,
        t_sim=float(data.time),
        t_wall=time.perf_counter() - t0_wall,
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
        ctrl=ctrl_preview,
        action=action.copy(),
        ee_pos=data.xpos[hand].copy(),
        ee_quat=ik.rotmat_to_quat_wxyz(hand_R),
        grasp_point=data.xpos[hand] + hand_R @ np.array([0.0, 0.0, control.GRASP_POINT_OFFSET]),
        cube_pos=data.xpos[ids["cube_body_id"]].copy(),
        cube_quat=data.xquat[ids["cube_body_id"]].copy(),
        gripper=scene.gripper_opening(data, ids),
        phase=phase,
    )


def build_meta(cfg: scene.TaskConfig, seed: int, episode_id: str, xml: str, model, data, ids) -> dict:
    return {
        "schema_version": "bc_state_v1",
        "episode_id": episode_id,
        "task": "pick_place_lowdim",
        "source": {
            "kind": "scripted_expert",
            "controller": "cartesian DLS-IK servo (vla_loop.control.Servo)",
            "human_teleoperation": False,
            "trained_policy": False,
            "causality": "record (s_k, a_k) immediately BEFORE mj_step(DECIMATION)",
        },
        "seed": seed,
        "git_commit": git_commit(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sim": {
            "engine": "mujoco",
            "version": mujoco.__version__,
            "physics_dt": float(model.opt.timestep),
            "control_hz": float(scene.CONTROL_HZ),
            "decimation": int(scene.DECIMATION),
            "expected_step_dt": round(1.0 / scene.CONTROL_HZ, 6),
            "integrator": "implicitfast",
            "render_mode": "off_state_only",
        },
        "robot": {
            "model": "franka_emika_panda (google-deepmind/mujoco_menagerie, Apache-2.0)",
            "menagerie_path": PANDA_DIR.as_posix(),
            "dof": 7,
            "gripper": "parallel_jaw (tendon-coupled, ctrl 0=closed 255=open)",
            "joint_names": scene.ARM_JOINTS,
            "joint_limits_rad": model.jnt_range[:7].tolist(),
            "grasp_point_offset_m": float(control.GRASP_POINT_OFFSET),
        },
        "action_space": {
            "dim": 8,
            "components": [
                "q1..q7 absolute joint position target (rad)",
                "gripper 0.0=open .. 1.0=closed",
            ],
            "rate_hz": float(scene.CONTROL_HZ),
        },
        "observation_space": {
            "modality": "low_dim_state",
            "state": [
                "qpos(16)",
                "qvel(15)",
                "ee_pos(3)",
                "ee_quat_wxyz(4)",
                "grasp_point(3)",
                "cube_pos(3)",
                "cube_quat_wxyz(4)",
                "gripper_opening_m(1)",
            ],
        },
        "frames": {
            "world": "right-handed, +z up, origin at robot base, metres",
            "robot_base": "identity with world (panda mounted at origin)",
            "ee": "hand body frame: +z = approach axis, +y = finger opening axis",
            "grasp_point": "ee_pos + R_ee @ [0, 0, grasp_point_offset_m] in world frame",
            "object": "cube body frame == world frame at spawn (axis-aligned)",
        },
        "workspace_bounds": scene.workspace_bounds(),
        "objects": {
            "cube": {
                "size_m": 2 * scene.CUBE_HALF_SIZE,
                "mass_kg": 0.08,
                "spawn_pos": data.xpos[ids["cube_body_id"]].tolist(),
            },
            "target": {"xy": list(cfg.target_xy), "radius_m": 0.045},
            "table": {"top_z": scene.TABLE_TOP_Z},
        },
        "success_criteria": {
            "pos_tolerance_m": SUCCESS_POS_TOL,
            "max_cube_z_m": float(SUCCESS_MAX_Z),
            "cube_released": True,
        },
        "scene_xml": xml,
    }


def _step_and_record(
    servo: control.Servo,
    writer: EpisodeWriter,
    phase: str,
) -> None:
    """Record (s_k, a_k) BEFORE stepping physics, then apply a_k and step."""
    action = np.concatenate([servo.q, [1.0 - servo.gripper_cmd / 255.0]])
    rec = capture_state_action(
        servo.data, servo.ids, writer.n, writer.t0_wall, action, phase
    )
    writer.add_step(rec)
    servo.send()
    servo.step(scene.DECIMATION)


def _cartesian_seg_causal(
    servo: control.Servo,
    writer: EpisodeWriter,
    p_start: np.ndarray,
    p_end: np.ndarray,
    R_target: np.ndarray,
    *,
    speed: float,
    phase: str,
    pos_tol: float = 0.004,
) -> None:
    dist_total = float(np.linalg.norm(p_end - p_start))
    dt_ctrl = 1.0 / scene.CONTROL_HZ
    n_interp = max(1, int(np.ceil(dist_total / max(speed * dt_ctrl, 1e-4))))

    for k in range(1, n_interp + 1):
        alpha = k / n_interp
        p_wp = (1.0 - alpha) * p_start + alpha * p_end
        diag = servo.solve_ik(p_wp, R_target)
        if diag["pos_err"] > 0.025 or diag["rot_err"] > 0.20:
            raise RuntimeError(
                f"ik_diverged@{phase}:pos={diag['pos_err']:.4f},rot={diag['rot_err']:.4f}"
            )
        _step_and_record(servo, writer, phase)

    for _ in range(10):
        if float(np.linalg.norm(servo.grasp_point() - p_end)) <= pos_tol:
            break
        servo.solve_ik(p_end, R_target)
        _step_and_record(servo, writer, phase)


def _gripper_seg_causal(
    servo: control.Servo,
    writer: EpisodeWriter,
    target_cmd: float,
    *,
    n: int,
    hold: int,
    phase: str,
) -> None:
    start_cmd = float(servo.gripper_cmd)
    for k in range(1, max(1, n) + 1):
        servo.gripper_cmd = start_cmd + (target_cmd - start_cmd) * (k / max(1, n))
        _step_and_record(servo, writer, phase)
    servo.gripper_cmd = float(target_cmd)
    for _ in range(max(0, hold)):
        _step_and_record(servo, writer, phase)


def run_episode(
    cfg: scene.TaskConfig,
    seed: int,
    episode_id: str,
    out_root: Path,
    *,
    cube_mass_kg: float = 0.08,
    cube_friction_slide: float = 1.4,
    mode: str = "id",
) -> dict:
    model, data, xml = scene.load_model(cfg)
    ids = scene.named_indices(model)
    if cube_mass_kg != 0.08:
        cid = ids["cube_body_id"]
        scale = cube_mass_kg / float(model.body_mass[cid])
        model.body_mass[cid] = cube_mass_kg
        model.body_inertia[cid] *= scale
    if cube_friction_slide != 1.4:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        model.geom_friction[gid, 0] = cube_friction_slide
    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)

    meta = build_meta(cfg, seed, episode_id, xml, model, data, ids)
    meta["collection_mode"] = mode
    meta["objects"]["cube"]["mass_kg"] = cube_mass_kg
    meta["objects"]["cube"]["friction_slide"] = cube_friction_slide
    servo = control.reset_to_ready(model, data, ids)
    writer = EpisodeWriter(out_root, episode_id, meta)

    t_sim_start = float(data.time)
    cube_p0 = data.xpos[ids["cube_body_id"]].copy()
    wp = control.waypoints_for(cfg, cube_p0[:2], float(cube_p0[2]))
    R = control.approach_rotation(0.0)

    failure = None
    try:
        # Uniform velocity profile across ID and DR-mix avoids multimodal action velocity
        # ambiguity in unimodal MLP BC and keeps episodes well under MAX_EVAL_STEPS=300.
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["hover"], R, speed=0.22, phase="hover")
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["grasp"], R, speed=0.10, phase="descend")
        _gripper_seg_causal(servo, writer, scene.GRIPPER_CLOSED, n=6, hold=8, phase="close_gripper")
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["lift"], R, speed=0.12, phase="lift")
        lifted_z = float(data.xpos[ids["cube_body_id"]][2])
        if lifted_z < scene.TABLE_TOP_Z + 0.05:
            failure = "grasp_failed_cube_not_lifted"
            raise RuntimeError(failure)
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["above_target"], R, speed=0.20, phase="transport")
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["place"], R, speed=0.09, phase="place")
        _gripper_seg_causal(servo, writer, scene.GRIPPER_OPEN, n=6, hold=8, phase="open_gripper")
        _cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["retreat"], R, speed=0.18, phase="retreat")
        for _ in range(8):
            _step_and_record(servo, writer, "settle")
    except RuntimeError as exc:
        failure = failure or str(exc)

    cube_pf = data.xpos[ids["cube_body_id"]].copy()
    dist_xy = float(np.linalg.norm(cube_pf[:2] - np.array(cfg.target_xy)))
    released = scene.gripper_opening(data, ids) > 0.03
    success = (
        failure is None
        and dist_xy <= SUCCESS_POS_TOL
        and float(cube_pf[2]) <= SUCCESS_MAX_Z
        and released
    )
    serviced = {
        "success": bool(success),
        "failure_reason": failure if not success else None,
        "final_cube_pos": cube_pf.tolist(),
        "target_xy": list(cfg.target_xy),
        "dist_to_target_xy_m": round(dist_xy, 4),
        "cube_released": bool(released),
        "ik_pos_err_max": round(max(s["pos_err"] for s in servo.ik_stats), 5),
        "ik_rot_err_max": round(max(s["rot_err"] for s in servo.ik_stats), 5),
    }
    outcome = {
        "status": "complete" if success else "failed",
        "outcome": serviced,
        "t_sim_start": round(t_sim_start, 6),
        "t_sim_end": round(float(data.time), 6),
        "duration_sim_s": round(float(data.time) - t_sim_start, 3),
    }
    if success:
        writer.close(outcome)
    else:
        writer.abort(outcome)
    return {
        "episode_id": episode_id,
        **serviced,
        "n_steps": writer.n,
        "duration_sim_s": outcome["duration_sim_s"],
    }


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_attempt_worker(args: tuple[int, int, str, str]) -> dict:
    attempt_idx, seed, stage_root_str, mode = args
    stage_root = Path(stage_root_str)
    rng = np.random.default_rng(seed)
    cfg, mass, fric = sample_task_with_dynamics(rng, mode=mode)
    tmp_id = f"attempt_{attempt_idx:04d}"
    ep_dir = stage_root / tmp_id
    if ep_dir.exists():
        shutil.rmtree(ep_dir)

    t0 = time.perf_counter()
    try:
        res = run_episode(
            cfg, seed, tmp_id, stage_root,
            cube_mass_kg=mass, cube_friction_slide=fric, mode=mode,
        )
    except Exception as exc:  # noqa: BLE001
        res = {
            "episode_id": tmp_id,
            "success": False,
            "failure_reason": f"exception:{type(exc).__name__}:{exc}",
        }
    res.update({
        "attempt": attempt_idx,
        "seed": seed,
        "mode": mode,
        "cube_mass_kg": mass,
        "cube_friction_slide": fric,
        "cube_xy": [round(v, 5) for v in cfg.cube_xy],
        "target_xy": [round(v, 5) for v in cfg.target_xy],
        "wall_s": round(time.perf_counter() - t0, 3),
        "_stage_dir": str(ep_dir),
    })
    return res


def _finalize_episode_dir(stage_dir: Path, dst_dir: Path, final_ep_id: str) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage_dir, dst_dir)
    meta_path = dst_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["episode_id"] = final_ep_id
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Collect low-dim scripted pick-and-place episodes.")
    ap.add_argument("--n", type=int, default=80, help="Target number of successful episodes.")
    ap.add_argument("--seed", type=int, default=1000, help="Base RNG seed.")
    ap.add_argument("--mode", choices=("id", "dr_mix"), default="id", help="Sampling regime.")
    ap.add_argument("--out", type=Path, default=RAW_DIR / "episodes", help="Output directory.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel CPU workers (capped at 4).")
    ap.add_argument("--clean", action="store_true", help="Clean output directory before collection.")
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    n = args.n
    seed0 = args.seed
    mode = args.mode
    out_root = args.out
    workers = max(1, min(int(args.workers), MAX_WORKERS_CAP))
    attempts_path = out_root.parent / f"attempts_{out_root.name}.jsonl" if out_root.name != "episodes" else out_root.parent / "attempts.jsonl"

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    attempts_path.parent.mkdir(parents=True, exist_ok=True)

    kept, next_attempt = 0, 1
    max_attempts = n * 8
    results: list[dict] = []
    t_total0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="bc_collect_stage_") as stage_td:
        stage_root = Path(stage_td)
        with attempts_path.open("w", encoding="utf-8") as log:
            while kept < n and next_attempt <= max_attempts:
                need = n - kept
                batch_sz = min(need, max_attempts - next_attempt + 1)
                batch_jobs = [
                    (next_attempt + i, seed0 + (next_attempt + i - 1), str(stage_root), mode)
                    for i in range(batch_sz)
                ]
                next_attempt += batch_sz

                if workers == 1 or batch_sz == 1:
                    _worker_init()
                    batch_res = [_run_attempt_worker(j) for j in batch_jobs]
                else:
                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=min(workers, batch_sz),
                        initializer=_worker_init,
                    ) as ex:
                        batch_res = list(ex.map(_run_attempt_worker, batch_jobs))

                for res in batch_res:
                    stage_dir = Path(res.pop("_stage_dir"))
                    if res["success"] and kept < n:
                        kept += 1
                        final_id = f"ep_{kept:04d}"
                        res["episode_id"] = final_id
                        if stage_dir.exists():
                            _finalize_episode_dir(stage_dir, out_root / final_id, final_id)
                    else:
                        fail_id = f"attempt_{res['attempt']:04d}"
                        res["episode_id"] = fail_id
                        if stage_dir.exists():
                            _finalize_episode_dir(stage_dir, out_root / "failed" / fail_id, fail_id)

                    log.write(json.dumps(res) + "\n")
                    log.flush()
                    results.append(res)

    ok = sum(1 for r in results if r["success"])
    summary = {
        "attempts": len(results),
        "kept": ok,
        "failed": len(results) - ok,
        "yield": round(ok / max(1, len(results)), 6),
        "seed0": seed0,
        "workers": workers,
        "total_wall_s": round(time.perf_counter() - t_total0, 2),
        "out_root": str(out_root),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if ok >= n else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
