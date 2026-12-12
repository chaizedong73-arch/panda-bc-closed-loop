"""Second task family: tabletop `push_cube_lowdim` (planar sliding contact push).

Reuses the exact same MuJoCo Franka Panda scene, 38-D low-dim observation space,
8-D joint+gripper action space, Project D QC/dedup/manifest pipeline, and 118K MLP
BC trainer to test cross-task generalization of the closed-loop methodology.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import bc, collect, control, eval_harness, features, manifest, scene
from .record import EpisodeWriter

# Sampling regions for push_cube (robot-base world frame, metres)
PUSH_ID_CUBE = dict(x=(0.36, 0.49), y=(-0.08, 0.14))
PUSH_ID_TARGET = dict(x=(0.44, 0.58), y=(-0.28, -0.06))
PUSH_DR_CUBE = dict(x=(0.34, 0.54), y=(-0.10, 0.20))
PUSH_DR_TARGET = dict(x=(0.42, 0.61), y=(-0.35, -0.04))
PUSH_MIN_DIST, PUSH_MAX_DIST = 0.14, 0.30

PUSH_POS_TOL = 0.025  # Identical strict 2.5 cm tolerance as pick_place
PUSH_MAX_Z = scene.TABLE_TOP_Z + scene.CUBE_HALF_SIZE + 0.012
PUSH_MAX_EVAL_STEPS = 260
MAX_WORKERS_CAP = 4


def sample_push_task(rng: np.random.Generator, mode: str = "id") -> tuple[scene.TaskConfig, float, float]:
    c_reg = PUSH_DR_CUBE if mode == "dr_mix" else PUSH_ID_CUBE
    t_reg = PUSH_DR_TARGET if mode == "dr_mix" else PUSH_ID_TARGET
    cx = cy = tx = ty = 0.0
    for _ in range(150):
        cx = float(rng.uniform(*c_reg["x"]))
        cy = float(rng.uniform(*c_reg["y"]))
        tx = float(rng.uniform(*t_reg["x"]))
        ty = float(rng.uniform(*t_reg["y"]))
        d = float(np.hypot(tx - cx, ty - cy))
        if PUSH_MIN_DIST <= d <= PUSH_MAX_DIST:
            break
    if mode == "dr_mix":
        mass = round(float(rng.uniform(0.04, 0.14)), 4)
        fric = round(float(rng.uniform(0.70, 2.00)), 4)
    else:
        mass = 0.08
        fric = 1.4
    return scene.TaskConfig(cube_xy=(cx, cy), target_xy=(tx, ty)), mass, fric


def _push_waypoints(cube_p0: np.ndarray, target_xy: tuple[float, float]) -> dict[str, np.ndarray]:
    c_xy = np.asarray(cube_p0[:2], dtype=float)
    t_xy = np.asarray(target_xy, dtype=float)
    vec = t_xy - c_xy
    dist = max(float(np.linalg.norm(vec)), 1e-6)
    u = vec / dist
    push_z = scene.TABLE_TOP_Z + 0.020
    hover_z = scene.TABLE_TOP_Z + 0.14

    pre_xy = c_xy - 0.075 * u
    # Closed Panda fingers half-thickness + cube half-size (~0.010 + 0.020 = 0.030 m)
    end_xy = t_xy - 0.030 * u
    pullback_xy = end_xy - 0.045 * u
    return {
        "hover_behind": np.array([pre_xy[0], pre_xy[1], hover_z], dtype=float),
        "descend_behind": np.array([pre_xy[0], pre_xy[1], push_z], dtype=float),
        "push_end": np.array([end_xy[0], end_xy[1], push_z], dtype=float),
        "pullback": np.array([pullback_xy[0], pullback_xy[1], push_z], dtype=float),
        "retreat": np.array([pullback_xy[0], pullback_xy[1], hover_z + 0.02], dtype=float),
    }


def run_push_episode(
    cfg: scene.TaskConfig,
    seed: int,
    episode_id: str,
    out_root: Path,
    *,
    cube_mass_kg: float = 0.08,
    cube_friction_slide: float = 1.4,
    mode: str = "id",
) -> dict[str, Any]:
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

    meta = collect.build_meta(cfg, seed, episode_id, xml, model, data, ids)
    meta["task"] = "push_cube_lowdim"
    meta["collection_mode"] = mode
    meta["objects"]["cube"]["mass_kg"] = cube_mass_kg
    meta["objects"]["cube"]["friction_slide"] = cube_friction_slide
    meta["success_criteria"] = {
        "pos_tolerance_m": PUSH_POS_TOL,
        "max_cube_z_m": float(PUSH_MAX_Z),
        "min_cube_disp_m": 0.06,
        "min_retreat_z_m": 0.08,
    }

    servo = control.reset_to_ready(model, data, ids)
    writer = EpisodeWriter(out_root, episode_id, meta)

    t_sim_start = float(data.time)
    cube_p0 = data.xpos[ids["cube_body_id"]].copy()
    wp = _push_waypoints(cube_p0, cfg.target_xy)
    R = control.approach_rotation(0.0)

    failure = None
    try:
        # 1) Close fingers into rigid pusher tip while safely above table
        collect._gripper_seg_causal(servo, writer, scene.GRIPPER_CLOSED, n=6, hold=2, phase="close_gripper")
        # 2) Move behind cube along target vector
        collect._cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["hover_behind"], R, speed=0.22, phase="hover")
        # 3) Descend behind cube
        collect._cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["descend_behind"], R, speed=0.12, phase="descend")
        # 4) Linear push across tabletop (precision phase name `place` so BC precision weighting applies!)
        collect._cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["push_end"], R, speed=0.11, phase="place")
        # 5) Pull back slightly & lift clear
        collect._cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["pullback"], R, speed=0.14, phase="retreat")
        collect._cartesian_seg_causal(servo, writer, servo.grasp_point(), wp["retreat"], R, speed=0.18, phase="retreat")
        for _ in range(8):
            collect._step_and_record(servo, writer, "settle")
    except RuntimeError as exc:
        failure = failure or str(exc)

    cube_pf = data.xpos[ids["cube_body_id"]].copy()
    dist_xy = float(np.linalg.norm(cube_pf[:2] - np.array(cfg.target_xy)))
    disp_xy = float(np.linalg.norm(cube_pf[:2] - cube_p0[:2]))
    retreated = float(servo.grasp_point()[2]) >= 0.08
    success = (
        failure is None
        and dist_xy <= PUSH_POS_TOL
        and scene.TABLE_TOP_Z - 0.01 <= float(cube_pf[2]) <= PUSH_MAX_Z
        and disp_xy >= 0.06
        and retreated
    )
    serviced = {
        "success": bool(success),
        "failure_reason": failure if not success else None,
        "final_cube_pos": cube_pf.tolist(),
        "target_xy": list(cfg.target_xy),
        "dist_to_target_xy_m": round(dist_xy, 4),
        "cube_disp_xy_m": round(disp_xy, 4),
        "ee_retreated": bool(retreated),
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


def _collect_worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _collect_push_worker(args: tuple[int, int, str, str]) -> dict[str, Any]:
    attempt_idx, seed, stage_str, mode = args
    stage_root = Path(stage_str)
    rng = np.random.default_rng(seed)
    cfg, mass, fric = sample_push_task(rng, mode=mode)
    tmp_id = f"attempt_{attempt_idx:04d}"
    ep_dir = stage_root / tmp_id
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    t0 = time.perf_counter()
    try:
        res = run_push_episode(
            cfg, seed, tmp_id, stage_root,
            cube_mass_kg=mass, cube_friction_slide=fric, mode=mode,
        )
    except Exception as exc:  # noqa: BLE001
        res = {"episode_id": tmp_id, "success": False, "failure_reason": f"exception:{type(exc).__name__}:{exc}"}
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


def collect_push_dataset(
    n_id: int,
    n_dr: int,
    out_root: Path,
    *,
    seed_id: int = 5000,
    seed_dr: int = 6000,
    workers: int = 4,
) -> dict[str, Any]:
    workers = max(1, min(int(workers), MAX_WORKERS_CAP))
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    attempts_path = out_root.parent / f"attempts_{out_root.name}.jsonl"

    t0_all = time.perf_counter()
    total_kept = 0
    all_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="push_collect_stage_") as td:
        stage_root = Path(td)
        with attempts_path.open("w", encoding="utf-8") as log:
            for mode, target_n, seed0 in (("id", n_id, seed_id), ("dr_mix", n_dr, seed_dr)):
                kept_mode = 0
                next_attempt = 1
                max_att = target_n * 6
                while kept_mode < target_n and next_attempt <= max_att:
                    need = target_n - kept_mode
                    bsz = min(need, max_att - next_attempt + 1)
                    jobs = [(next_attempt + i, seed0 + (next_attempt + i - 1), str(stage_root), mode) for i in range(bsz)]
                    next_attempt += bsz
                    if workers == 1 or bsz == 1:
                        _collect_worker_init()
                        batch = [_collect_push_worker(j) for j in jobs]
                    else:
                        with concurrent.futures.ProcessPoolExecutor(
                            max_workers=min(workers, bsz), initializer=_collect_worker_init
                        ) as ex:
                            batch = list(ex.map(_collect_push_worker, jobs))
                    for res in batch:
                        sdir = Path(res.pop("_stage_dir"))
                        if res["success"] and kept_mode < target_n:
                            kept_mode += 1
                            total_kept += 1
                            final_id = f"ep_{total_kept:04d}"
                            res["episode_id"] = final_id
                            if sdir.exists():
                                collect._finalize_episode_dir(sdir, out_root / final_id, final_id)
                        else:
                            fail_id = f"{mode}_a{res['attempt']:04d}"
                            res["episode_id"] = fail_id
                            if sdir.exists():
                                collect._finalize_episode_dir(sdir, out_root / "failed" / fail_id, fail_id)
                        log.write(json.dumps(res) + "\n")
                        log.flush()
                        all_results.append(res)

    ok = sum(1 for r in all_results if r["success"])
    return {
        "attempts": len(all_results),
        "kept": total_kept,
        "failed": len(all_results) - ok,
        "yield": round(ok / max(1, len(all_results)), 6),
        "workers": workers,
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
        "out_root": str(out_root),
    }


def build_push_eval_suite() -> list[eval_harness.EvalCase]:
    """Fixed 50-seed unseen evaluation suite for push_cube (seeds 9500..9714)."""
    cases: list[eval_harness.EvalCase] = []
    # P1: ID standard (20 seeds: 9500..9519)
    for seed in range(9500, 9520):
        rng = np.random.default_rng(seed)
        cfg, mass, fric = sample_push_task(rng, mode="id")
        cases.append(eval_harness.EvalCase("P1_id_standard", seed, cfg.cube_xy, cfg.target_xy, mass, fric))
    # P2: OOD position (15 seeds: 9600..9614)
    for seed in range(9600, 9615):
        rng = np.random.default_rng(seed)
        mode = seed % 3
        if mode == 0:
            cx = float(rng.uniform(0.36, 0.49))
            cy = float(rng.uniform(0.15, 0.20))
            tx = float(rng.uniform(0.44, 0.58))
            ty = float(rng.uniform(-0.24, -0.06))
        elif mode == 1:
            cx = float(rng.uniform(0.36, 0.49))
            cy = float(rng.uniform(-0.08, 0.10))
            tx = float(rng.uniform(0.44, 0.58))
            ty = float(rng.uniform(-0.34, -0.30))
        else:
            cx = float(rng.uniform(0.50, 0.54))
            cy = float(rng.uniform(-0.04, 0.14))
            tx = float(rng.uniform(0.44, 0.59))
            ty = float(rng.uniform(-0.28, -0.10))
        cases.append(eval_harness.EvalCase(
            "P2_ood_position", seed, (round(cx, 5), round(cy, 5)), (round(tx, 5), round(ty, 5))
        ))
    # P3: Dynamics shift (15 seeds: 9700..9714) — mass & sliding friction shift
    for seed in range(9700, 9715):
        rng = np.random.default_rng(seed)
        cfg, _, _ = sample_push_task(rng, mode="id")
        mass = round(float(rng.uniform(0.04, 0.14)), 4)
        fric = round(float(rng.uniform(0.70, 2.00)), 4)
        cases.append(eval_harness.EvalCase("P3_dynamics_shift", seed, cfg.cube_xy, cfg.target_xy, mass, fric))
    return cases


def rollout_push_case(
    case: eval_harness.EvalCase,
    *,
    policy_kind: str,
    loaded_policy: bc.LoadedBCPolicy | None = None,
    exec_steps: int = 1,
    action_delay_steps: int = 0,
    delay_compensation: bool = False,
    temporal_ensemble_m: float | None = 0.05,
    crisp_gripper: bool = True,
    max_steps: int = PUSH_MAX_EVAL_STEPS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, data, ids = eval_harness._load_case_model(case)
    control.reset_to_ready(model, data, ids)

    jlim = model.jnt_range[:7].copy()
    target_xy = np.asarray(case.target_xy, dtype=np.float32)
    hand_id = ids["hand_body_id"]
    cube_id = ids["cube_body_id"]
    grip_act_id = ids["gripper_actuator_id"]
    cube_init_xy = data.xpos[cube_id][:2].copy()

    rng_rand = np.random.default_rng(case.seed * 31 + 7)
    init_hold = np.concatenate([data.qpos[:7].astype(np.float32), np.array([0.0], dtype=np.float32)])
    prev_action = init_hold.copy()
    delay_k = max(0, int(action_delay_steps))
    delay_queue: list[np.ndarray] = [init_hold.copy() for _ in range(delay_k)]

    chunk_buf: np.ndarray | None = None
    chunk_ptr = 0
    ens_preds: dict[int, list[np.ndarray]] = {}
    step_exec = max(1, min(int(exec_steps), loaded_policy.chunk_len if loaded_policy else 1))

    approached = False
    contacted = False
    pushed_halfway = False
    settled_streak = 0
    steps_run = 0
    init_dist = float(np.linalg.norm(cube_init_xy - target_xy))

    for step in range(max_steps):
        hand_p = data.xpos[hand_id].copy()
        hand_R = data.xmat[hand_id].reshape(3, 3)
        grasp_pt = hand_p + hand_R @ np.array([0.0, 0.0, control.GRASP_POINT_OFFSET])
        cube_p = data.xpos[cube_id].copy()
        grip_open = scene.gripper_opening(data, ids)

        d_gc_xy = float(np.linalg.norm(grasp_pt[:2] - cube_p[:2]))
        d_ct_xy = float(np.linalg.norm(cube_p[:2] - target_xy))
        disp_xy = float(np.linalg.norm(cube_p[:2] - cube_init_xy))

        if d_gc_xy <= 0.095 and float(grasp_pt[2]) <= 0.045:
            approached = True
        if disp_xy >= 0.015:
            contacted = True
        if d_ct_xy <= 0.5 * init_dist:
            pushed_halfway = True

        if (
            d_ct_xy <= PUSH_POS_TOL
            and scene.TABLE_TOP_Z - 0.01 <= float(cube_p[2]) <= PUSH_MAX_Z
            and disp_xy >= 0.06
            and float(grasp_pt[2]) >= 0.08
        ):
            settled_streak += 1
            if settled_streak >= 10:
                break
        else:
            settled_streak = 0

        if policy_kind == "random":
            dq = rng_rand.uniform(-0.08, 0.08, size=7)
            q_cmd = np.clip(data.qpos[:7] + dq, jlim[:, 0], jlim[:, 1])
            g_cmd = float(rng_rand.uniform(0.0, 1.0))
            act = np.concatenate([q_cmd, [g_cmd]]).astype(np.float32)
        else:
            assert loaded_policy is not None
            lookahead = delay_k if delay_compensation else 0
            if temporal_ensemble_m is not None:
                if step % step_exec == 0:
                    obs = features.build_obs_vector(
                        qpos_arm=data.qpos[:7], qvel_arm=data.qvel[:7], gripper=grip_open,
                        ee_pos=hand_p, grasp_point=grasp_pt, cube_pos=cube_p,
                        target_xy=target_xy, prev_action=prev_action, obs_mode=loaded_policy.obs_mode,
                    )
                    pred_chunk = loaded_policy.predict_chunk(obs, data.qpos[:7], joint_limits=jlim)
                    for h in range(pred_chunk.shape[0]):
                        ens_preds.setdefault(step + h, []).append(pred_chunk[h])
                target_t = step + lookahead
                cands = ens_preds.get(target_t) or ens_preds[max(ens_preds.keys())]
                ens_preds.pop(step - 1, None)
                w = np.exp(-float(temporal_ensemble_m) * np.arange(len(cands), dtype=np.float32))
                w /= w.sum()
                act = np.sum(np.stack(cands, axis=0) * w[:, None], axis=0).astype(np.float32)
            else:
                if chunk_buf is None or chunk_ptr >= step_exec:
                    obs = features.build_obs_vector(
                        qpos_arm=data.qpos[:7], qvel_arm=data.qvel[:7], gripper=grip_open,
                        ee_pos=hand_p, grasp_point=grasp_pt, cube_pos=cube_p,
                        target_xy=target_xy, prev_action=prev_action, obs_mode=loaded_policy.obs_mode,
                    )
                    chunk_buf = loaded_policy.predict_chunk(obs, data.qpos[:7], joint_limits=jlim)
                    chunk_ptr = 0
                act = chunk_buf[min(chunk_ptr + lookahead, chunk_buf.shape[0] - 1)].copy()
                chunk_ptr += 1

            if crisp_gripper:
                if float(act[7]) >= 0.80:
                    act[7] = 1.0
                elif float(act[7]) <= 0.15:
                    act[7] = 0.0

        if delay_k > 0:
            delay_queue.append(act.copy())
            applied = delay_queue.pop(0)
        else:
            applied = act

        data.ctrl[:7] = applied[:7]
        data.ctrl[grip_act_id] = (1.0 - float(applied[7])) * 255.0
        for _ in range(scene.DECIMATION):
            mujoco.mj_step(model, data)
        prev_action = applied
        steps_run = step + 1

    cube_pf = data.xpos[cube_id].copy()
    hand_p = data.xpos[hand_id].copy()
    hand_R = data.xmat[hand_id].reshape(3, 3)
    grasp_pt = hand_p + hand_R @ np.array([0.0, 0.0, control.GRASP_POINT_OFFSET])
    final_dist_xy = float(np.linalg.norm(cube_pf[:2] - target_xy))
    disp_xy = float(np.linalg.norm(cube_pf[:2] - cube_init_xy))
    retreated = float(grasp_pt[2]) >= 0.08
    success = (
        final_dist_xy <= PUSH_POS_TOL
        and scene.TABLE_TOP_Z - 0.01 <= float(cube_pf[2]) <= PUSH_MAX_Z
        and disp_xy >= 0.06
        and retreated
    )
    if success:
        fb = None
    elif not approached:
        fb = "P_F1_approach_miss"
    elif not contacted:
        fb = "P_F2_no_contact"
    elif not pushed_halfway:
        fb = "P_F3_push_slip_or_stall"
    elif not retreated:
        fb = "P_F5_no_retreat"
    else:
        fb = "P_F4_final_offset"

    return {
        "task_family": case.task_family,
        "seed": case.seed,
        "cube_xy": list(case.cube_xy),
        "target_xy": list(case.target_xy),
        "cube_mass_kg": case.cube_mass_kg,
        "cube_friction_slide": case.cube_friction_slide,
        "success": bool(success),
        "milestones": {
            "approached": bool(approached),
            "contacted": bool(contacted),
            "pushed_halfway": bool(pushed_halfway),
            "retreated": bool(retreated),
        },
        "n_steps": steps_run,
        "cube_disp_xy_m": round(disp_xy, 4),
        "final_cube_pos": [round(float(v), 6) for v in cube_pf],
        "final_dist_xy_m": round(final_dist_xy, 4),
        "failure_bucket": fb,
        "wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }


_PW_POLICY: bc.LoadedBCPolicy | None = None
_PW_KIND: str = "random"
_PW_EXEC: int = 1
_PW_DELAY: int = 0
_PW_COMP: bool = False
_PW_M: float | None = 0.05
_PW_CRISP: bool = True


def _init_pw(kind: str, ckpt: str | None, ex: int, dl: int, cp: bool, m: float | None, cg: bool) -> None:
    global _PW_POLICY, _PW_KIND, _PW_EXEC, _PW_DELAY, _PW_COMP, _PW_M, _PW_CRISP
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _PW_KIND, _PW_EXEC, _PW_DELAY, _PW_COMP, _PW_M, _PW_CRISP = kind, ex, dl, cp, m, cg
    _PW_POLICY = bc.LoadedBCPolicy(Path(ckpt), threads=1) if (kind == "bc" and ckpt) else None


def _run_pw(case: eval_harness.EvalCase) -> dict[str, Any]:
    return rollout_push_case(
        case, policy_kind=_PW_KIND, loaded_policy=_PW_POLICY,
        exec_steps=_PW_EXEC, action_delay_steps=_PW_DELAY,
        delay_compensation=_PW_COMP, temporal_ensemble_m=_PW_M, crisp_gripper=_PW_CRISP,
    )


def eval_push_suite(
    cases: list[eval_harness.EvalCase],
    *,
    policy_name: str,
    policy_kind: str,
    ckpt_path: Path | None = None,
    exec_steps: int = 1,
    action_delay_steps: int = 0,
    delay_compensation: bool = False,
    temporal_ensemble_m: float | None = 0.05,
    crisp_gripper: bool = True,
    workers: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workers = max(1, min(int(workers), MAX_WORKERS_CAP))
    t0 = time.perf_counter()
    if workers == 1:
        _init_pw(policy_kind, str(ckpt_path) if ckpt_path else None, exec_steps, action_delay_steps, delay_compensation, temporal_ensemble_m, crisp_gripper)
        eps = [_run_pw(c) for c in cases]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_init_pw,
            initargs=(policy_kind, str(ckpt_path) if ckpt_path else None, exec_steps, action_delay_steps, delay_compensation, temporal_ensemble_m, crisp_gripper),
        ) as ex:
            eps = list(ex.map(_run_pw, cases))
    wall_s = round(time.perf_counter() - t0, 2)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in eps:
        by_fam.setdefault(e["task_family"], []).append(e)
    fam_sum = {}
    for fam, feps in sorted(by_fam.items()):
        ok = sum(1 for e in feps if e["success"])
        fam_sum[fam] = {
            "n": len(feps),
            "success": ok,
            "success_rate": round(ok / max(1, len(feps)), 6),
            "success_pct": round(100.0 * ok / max(1, len(feps)), 2),
            "mean_final_dist_xy_m": round(float(np.mean([e["final_dist_xy_m"] for e in feps])), 4),
        }
    total_ok = sum(1 for e in eps if e["success"])
    fb_counts: dict[str, int] = {}
    for e in eps:
        if e["failure_bucket"]:
            fb_counts[e["failure_bucket"]] = fb_counts.get(e["failure_bucket"], 0) + 1
    summary = {
        "task": "push_cube_lowdim",
        "policy_name": policy_name,
        "policy_kind": policy_kind,
        "overall": {
            "n": len(eps),
            "success": total_ok,
            "success_rate": round(total_ok / max(1, len(eps)), 6),
            "success_pct": round(100.0 * total_ok / max(1, len(eps)), 2),
        },
        "by_family": fam_sum,
        "failure_buckets": fb_counts,
        "eval_control": {
            "exec_steps": exec_steps,
            "temporal_ensemble_m": temporal_ensemble_m,
            "action_delay_ms": action_delay_steps * 50,
            "delay_compensation": delay_compensation,
        },
        "eval_wall_s": wall_s,
    }
    return summary, eps
