"""Fixed evaluation harness for low-dim state BC policies + random baseline.

Guarantees:
  - Fixed, disjoint 50-seed benchmark across 3 task families (T1 ID, T2 OOD pos, T3 dynamics shift).
  - Identical deterministic reset protocol (`control.reset_to_ready`) across all policies.
  - Progressive 5-stage milestone funnel + automatic 5-bucket failure attribution.
  - Strict <= 4 CPU worker cap (staggered safely alongside Project B).
  - Same-seed dual-run consistency verification gate.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import bc, collect, control, features, manifest, scene
from .paths import serialized_path

MAX_WORKERS_CAP = 4
MAX_EVAL_STEPS = 300


@dataclasses.dataclass(frozen=True)
class EvalCase:
    task_family: str
    seed: int
    cube_xy: tuple[float, float]
    target_xy: tuple[float, float]
    cube_mass_kg: float = 0.08
    cube_friction_slide: float = 1.4


def build_fixed_eval_suite() -> list[EvalCase]:
    """Build deterministic 50-episode evaluation suite strictly disjoint from train seeds."""
    cases: list[EvalCase] = []

    # T1: In-distribution standard (20 seeds: 9000..9019)
    for seed in range(9000, 9020):
        rng = np.random.default_rng(seed)
        cfg = collect.sample_task(rng)
        cases.append(EvalCase(
            task_family="T1_id_standard",
            seed=seed,
            cube_xy=cfg.cube_xy,
            target_xy=cfg.target_xy,
        ))

    # T2: Out-of-distribution position extrapolation (15 seeds: 9100..9114)
    # Shift cube or target 4-6 cm outside the training sampling box while staying reachable.
    for seed in range(9100, 9115):
        rng = np.random.default_rng(seed)
        mode = seed % 3
        if mode == 0:
            # Cube shifted further left (+y beyond 0.16)
            cx = float(rng.uniform(0.36, 0.52))
            cy = float(rng.uniform(0.19, 0.24))
            tx = float(rng.uniform(0.46, 0.62))
            ty = float(rng.uniform(-0.32, -0.14))
        elif mode == 1:
            # Target shifted further right (-y beyond -0.34)
            cx = float(rng.uniform(0.36, 0.52))
            cy = float(rng.uniform(-0.10, 0.14))
            tx = float(rng.uniform(0.46, 0.62))
            ty = float(rng.uniform(-0.40, -0.36))
        else:
            # Cube shifted closer to edge (+x beyond 0.52)
            cx = float(rng.uniform(0.55, 0.60))
            cy = float(rng.uniform(-0.08, 0.16))
            tx = float(rng.uniform(0.44, 0.58))
            ty = float(rng.uniform(-0.34, -0.16))
        cases.append(EvalCase(
            task_family="T2_ood_position",
            seed=seed,
            cube_xy=(round(cx, 5), round(cy, 5)),
            target_xy=(round(tx, 5), round(ty, 5)),
        ))

    # T3: Dynamics shift (15 seeds: 9200..9214) — ID positions with mass & friction perturbation
    # Calibrated to Menagerie Panda's default actuator8 physical feasibility envelope
    # (kp=100 N/m -> ~2.0 N normal clamping force on 4 cm cube; verified Oracle ceiling = 12/15 = 80.0%,
    # vs infeasible mass up to 0.24 kg / friction 0.35 where even Oracle scored 1/15 = 6.7%).
    for seed in range(9200, 9215):
        rng = np.random.default_rng(seed)
        cfg = collect.sample_task(rng)
        mass = float(rng.uniform(0.04, 0.10))
        fric = float(rng.uniform(1.10, 2.00))
        cases.append(EvalCase(
            task_family="T3_dynamics_shift",
            seed=seed,
            cube_xy=cfg.cube_xy,
            target_xy=cfg.target_xy,
            cube_mass_kg=round(mass, 4),
            cube_friction_slide=round(fric, 4),
        ))

    return cases


def _load_case_model(case: EvalCase) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    cfg = scene.TaskConfig(cube_xy=case.cube_xy, target_xy=case.target_xy)
    model, data, _ = scene.load_model(cfg)
    ids = scene.named_indices(model)

    # Apply dynamics perturbations (T3) cleanly via MuJoCo model parameters
    cube_body_id = ids["cube_body_id"]
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    if case.cube_mass_kg != 0.08:
        scale = case.cube_mass_kg / float(model.body_mass[cube_body_id])
        model.body_mass[cube_body_id] = case.cube_mass_kg
        model.body_inertia[cube_body_id] *= scale
    if case.cube_friction_slide != 1.4:
        model.geom_friction[cube_geom_id, 0] = case.cube_friction_slide
    mujoco.mj_setConst(model, data)
    return model, data, ids


def classify_failure(
    *,
    success: bool,
    reached: bool,
    lifted: bool,
    cube_released: bool,
    final_dist_xy: float,
    final_cube_z: float,
) -> tuple[str | None, str | None]:
    """Return (failure_bucket, root_cause_taxonomy) for failed rollouts."""
    if success:
        return None, None
    if not reached:
        return "F1_approach_drift", "model_compounding_error"
    if not lifted:
        return "F2_grasp_miss_or_slip", "control_frequency_or_dynamics"
    if final_cube_z < scene.TABLE_TOP_Z - 0.01 or (final_dist_xy > 0.06 and final_cube_z <= collect.SUCCESS_MAX_Z):
        return "F3_transport_drop", "control_frequency_or_dynamics"
    if not cube_released:
        return "F5_release_or_timeout", "observation_aliasing"
    if final_dist_xy <= 0.06:
        return "F4_placement_offset", "action_adaptation"
    return "F3_transport_drop", "control_frequency_or_dynamics"


def rollout_case(
    case: EvalCase,
    *,
    policy_kind: str,
    loaded_policy: bc.LoadedBCPolicy | None = None,
    exec_steps: int | None = None,
    action_delay_steps: int = 0,
    delay_compensation: bool = False,
    temporal_ensemble_m: float | None = None,
    crisp_gripper: bool = False,
    max_steps: int = MAX_EVAL_STEPS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, data, ids = _load_case_model(case)
    control.reset_to_ready(model, data, ids)

    jlim = model.jnt_range[:7].copy()
    target_xy = np.asarray(case.target_xy, dtype=np.float32)
    hand_id = ids["hand_body_id"]
    cube_id = ids["cube_body_id"]
    grip_act_id = ids["gripper_actuator_id"]

    rng_rand = np.random.default_rng(case.seed * 31 + 7)
    init_hold = np.concatenate([data.qpos[:7].astype(np.float32), np.array([0.0], dtype=np.float32)])
    prev_action = init_hold.copy()
    delay_k = max(0, int(action_delay_steps))
    delay_queue: list[np.ndarray] = [init_hold.copy() for _ in range(delay_k)]
    grip_latch = 0.0  # hysteresis latch for crisp gripper clamping (0.0=open, 1.0=closed)

    chunk_buf: np.ndarray | None = None
    chunk_ptr = 0
    ens_preds: dict[int, list[np.ndarray]] = {}
    if policy_kind == "bc":
        assert loaded_policy is not None
        step_exec = exec_steps if exec_steps is not None else min(4, loaded_policy.chunk_len)
        step_exec = max(1, min(step_exec, loaded_policy.chunk_len))
    else:
        step_exec = 1

    reached = False
    grasped = False
    lifted = False
    placed = False
    max_cube_z = float(data.xpos[cube_id][2])
    min_grasp_cube_xy = float("inf")
    settled_success_streak = 0
    steps_run = 0

    for step in range(max_steps):
        hand_p = data.xpos[hand_id].copy()
        hand_R = data.xmat[hand_id].reshape(3, 3)
        grasp_pt = hand_p + hand_R @ np.array([0.0, 0.0, control.GRASP_POINT_OFFSET])
        cube_p = data.xpos[cube_id].copy()
        grip_open = scene.gripper_opening(data, ids)

        d_gc_xy = float(np.linalg.norm(grasp_pt[:2] - cube_p[:2]))
        d_gc_3d = float(np.linalg.norm(grasp_pt - cube_p))
        d_ct_xy = float(np.linalg.norm(cube_p[:2] - target_xy))
        min_grasp_cube_xy = min(min_grasp_cube_xy, d_gc_xy)
        max_cube_z = max(max_cube_z, float(cube_p[2]))

        if d_gc_xy <= 0.030 and float(grasp_pt[2]) <= 0.060:
            reached = True
        if grip_open <= 0.028 and d_gc_3d <= 0.035:
            grasped = True
        if float(cube_p[2]) >= scene.TABLE_TOP_Z + 0.08:
            lifted = True
        if lifted and d_ct_xy <= 0.035 and float(cube_p[2]) <= 0.040:
            placed = True

        # Early stop once cleanly placed, released, and settled for 12 steps
        if (
            lifted
            and d_ct_xy <= collect.SUCCESS_POS_TOL
            and float(cube_p[2]) <= collect.SUCCESS_MAX_Z
            and grip_open > 0.030
            and float(grasp_pt[2]) >= 0.08
        ):
            settled_success_streak += 1
            if settled_success_streak >= 12:
                break
        else:
            settled_success_streak = 0

        # Compute action
        if policy_kind == "random":
            dq = rng_rand.uniform(-0.08, 0.08, size=7)
            q_cmd = np.clip(data.qpos[:7] + dq, jlim[:, 0], jlim[:, 1])
            g_cmd = float(rng_rand.uniform(0.0, 1.0))
            act = np.concatenate([q_cmd, [g_cmd]]).astype(np.float32)
        elif policy_kind == "bc":
            assert loaded_policy is not None
            # Target execution timestamp: when delay_compensation=True, emit the action
            # aligned with the future step (step + delay_k) when it will actually hit actuators.
            lookahead = delay_k if delay_compensation else 0
            if temporal_ensemble_m is not None:
                # Replan every `step_exec` steps (works cleanly for exec_1 / exec_4 / exec_8!)
                if step % step_exec == 0:
                    obs = features.build_obs_vector(
                        qpos_arm=data.qpos[:7],
                        qvel_arm=data.qvel[:7],
                        gripper=grip_open,
                        ee_pos=hand_p,
                        grasp_point=grasp_pt,
                        cube_pos=cube_p,
                        target_xy=target_xy,
                        prev_action=prev_action,
                        obs_mode=loaded_policy.obs_mode,
                    )
                    pred_chunk = loaded_policy.predict_chunk(obs, data.qpos[:7], joint_limits=jlim)
                    for h in range(pred_chunk.shape[0]):
                        ens_preds.setdefault(step + h, []).append(pred_chunk[h])

                target_t = step + lookahead
                cands = ens_preds.get(target_t)
                if not cands:
                    # Fallback to latest predicted horizon entry if lookahead exceeds buffer
                    latest_t = max(ens_preds.keys())
                    cands = ens_preds[latest_t]
                # Prune past timestamps strictly before current step
                ens_preds.pop(step - 1, None)
                weights = np.exp(-float(temporal_ensemble_m) * np.arange(len(cands), dtype=np.float32))
                weights /= weights.sum()
                act = np.sum(np.stack(cands, axis=0) * weights[:, None], axis=0).astype(np.float32)
            else:
                if chunk_buf is None or chunk_ptr >= step_exec:
                    obs = features.build_obs_vector(
                        qpos_arm=data.qpos[:7],
                        qvel_arm=data.qvel[:7],
                        gripper=grip_open,
                        ee_pos=hand_p,
                        grasp_point=grasp_pt,
                        cube_pos=cube_p,
                        target_xy=target_xy,
                        prev_action=prev_action,
                        obs_mode=loaded_policy.obs_mode,
                    )
                    chunk_buf = loaded_policy.predict_chunk(obs, data.qpos[:7], joint_limits=jlim)
                    chunk_ptr = 0
                idx_use = min(chunk_ptr + lookahead, chunk_buf.shape[0] - 1)
                act = chunk_buf[idx_use].copy()
                chunk_ptr += 1

            # Optional gentle gripper saturation: preserves smooth open/close timing while
            # guaranteeing full 100% clamping force once closed (>=0.80) and full release (<=0.15).
            if crisp_gripper:
                g_val = float(act[7])
                if g_val >= 0.80:
                    act[7] = 1.0
                elif g_val <= 0.15:
                    act[7] = 0.0
        else:
            raise ValueError(f"unknown policy_kind: {policy_kind!r}")

        # Apply optional control latency (FIFO delay buffer: delay_k * 50 ms at 20 Hz)
        if delay_k > 0:
            delay_queue.append(act.copy())
            applied_act = delay_queue.pop(0)
        else:
            applied_act = act

        data.ctrl[:7] = applied_act[:7]
        data.ctrl[grip_act_id] = (1.0 - float(applied_act[7])) * 255.0
        for _ in range(scene.DECIMATION):
            mujoco.mj_step(model, data)
        prev_action = applied_act
        steps_run = step + 1

    cube_pf = data.xpos[cube_id].copy()
    final_dist_xy = float(np.linalg.norm(cube_pf[:2] - target_xy))
    final_grip = scene.gripper_opening(data, ids)
    released = final_grip > 0.030
    success = (
        lifted
        and final_dist_xy <= collect.SUCCESS_POS_TOL
        and scene.TABLE_TOP_Z - 0.01 <= float(cube_pf[2]) <= collect.SUCCESS_MAX_Z
        and released
    )
    fail_bucket, root_cause = classify_failure(
        success=success,
        reached=reached,
        lifted=lifted,
        cube_released=released,
        final_dist_xy=final_dist_xy,
        final_cube_z=float(cube_pf[2]),
    )
    return {
        "task_family": case.task_family,
        "seed": case.seed,
        "cube_xy": list(case.cube_xy),
        "target_xy": list(case.target_xy),
        "cube_mass_kg": case.cube_mass_kg,
        "cube_friction_slide": case.cube_friction_slide,
        "success": bool(success),
        "milestones": {
            "reached": bool(reached),
            "grasped": bool(grasped),
            "lifted": bool(lifted),
            "placed": bool(placed),
        },
        "n_steps": steps_run,
        "max_cube_z_m": round(max_cube_z, 4),
        "min_grasp_cube_xy_m": round(min_grasp_cube_xy, 4),
        "final_cube_pos": [round(float(v), 6) for v in cube_pf],
        "final_dist_xy_m": round(final_dist_xy, 4),
        "final_gripper_m": round(final_grip, 4),
        "cube_released": bool(released),
        "failure_bucket": fail_bucket,
        "root_cause": root_cause,
        "wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }


_WORKER_POLICY: bc.LoadedBCPolicy | None = None
_WORKER_POLICY_KIND: str = "random"
_WORKER_EXEC_STEPS: int | None = None
_WORKER_DELAY_STEPS: int = 0
_WORKER_DELAY_COMP: bool = False
_WORKER_ENS_M: float | None = None
_WORKER_CRISP_GRIP: bool = False


def _init_eval_worker(
    policy_kind: str,
    ckpt_path_str: str | None,
    exec_steps: int | None,
    action_delay_steps: int = 0,
    delay_compensation: bool = False,
    temporal_ensemble_m: float | None = None,
    crisp_gripper: bool = False,
) -> None:
    global _WORKER_POLICY, _WORKER_POLICY_KIND, _WORKER_EXEC_STEPS
    global _WORKER_DELAY_STEPS, _WORKER_DELAY_COMP, _WORKER_ENS_M, _WORKER_CRISP_GRIP
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_POLICY_KIND = policy_kind
    _WORKER_EXEC_STEPS = exec_steps
    _WORKER_DELAY_STEPS = int(action_delay_steps)
    _WORKER_DELAY_COMP = bool(delay_compensation)
    _WORKER_ENS_M = temporal_ensemble_m
    _WORKER_CRISP_GRIP = bool(crisp_gripper)
    if policy_kind == "bc" and ckpt_path_str:
        _WORKER_POLICY = bc.LoadedBCPolicy(Path(ckpt_path_str), threads=1)
    else:
        _WORKER_POLICY = None


def _eval_worker_fn(case: EvalCase) -> dict[str, Any]:
    return rollout_case(
        case,
        policy_kind=_WORKER_POLICY_KIND,
        loaded_policy=_WORKER_POLICY,
        exec_steps=_WORKER_EXEC_STEPS,
        action_delay_steps=_WORKER_DELAY_STEPS,
        delay_compensation=_WORKER_DELAY_COMP,
        temporal_ensemble_m=_WORKER_ENS_M,
        crisp_gripper=_WORKER_CRISP_GRIP,
    )


def summarize_eval(
    episodes: list[dict[str, Any]],
    *,
    policy_name: str,
    policy_kind: str,
    ckpt_path: Path | None,
    workers: int,
    wall_s: float,
) -> dict[str, Any]:
    by_family: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_family.setdefault(ep["task_family"], []).append(ep)

    family_summary: dict[str, Any] = {}
    for fam, eps in sorted(by_family.items()):
        n = len(eps)
        ok = sum(1 for e in eps if e["success"])
        family_summary[fam] = {
            "n": n,
            "success": ok,
            "success_rate": round(ok / max(1, n), 6),
            "milestones_rate": {
                m: round(sum(1 for e in eps if e["milestones"][m]) / max(1, n), 4)
                for m in ("reached", "grasped", "lifted", "placed")
            },
            "mean_final_dist_xy_m": round(float(np.mean([e["final_dist_xy_m"] for e in eps])), 4),
            "mean_steps": round(float(np.mean([e["n_steps"] for e in eps])), 1),
        }

    total_n = len(episodes)
    total_ok = sum(1 for e in episodes if e["success"])
    fail_buckets: dict[str, int] = {}
    root_causes: dict[str, int] = {}
    for e in episodes:
        if e["failure_bucket"]:
            fail_buckets[e["failure_bucket"]] = fail_buckets.get(e["failure_bucket"], 0) + 1
        if e["root_cause"]:
            root_causes[e["root_cause"]] = root_causes.get(e["root_cause"], 0) + 1

    ckpt_meta = None
    if ckpt_path is not None and ckpt_path.is_file():
        lp = bc.LoadedBCPolicy(ckpt_path, threads=1)
        ckpt_meta = {
            "path": serialized_path(ckpt_path),
            "sha256": lp.ckpt_sha256,
            "manifest": lp.manifest_info,
            "config": lp.cfg,
        }

    return {
        "policy_name": policy_name,
        "policy_kind": policy_kind,
        "checkpoint": ckpt_meta,
        "git_commit": manifest.git_commit(),
        "triple": {
            "hardware": "WSL2 Ubuntu CPU-only (12 logical cores, 9 GB RAM, no GPU)",
            "concurrency": f"workers={workers} (capped <= 4 cores, OMP_NUM_THREADS=1/worker)",
            "input_distribution": "50 fixed unseen seeds: T1_id_standard(20) + T2_ood_position(15) + T3_dynamics_shift(15)",
        },
        "overall": {
            "n": total_n,
            "success": total_ok,
            "success_rate": round(total_ok / max(1, total_n), 6),
            "success_pct": round(100.0 * total_ok / max(1, total_n), 2),
        },
        "by_family": family_summary,
        "failure_buckets": fail_buckets,
        "root_causes": root_causes,
        "eval_wall_s": round(wall_s, 2),
    }


def run_eval_suite(
    cases: list[EvalCase],
    *,
    policy_name: str,
    policy_kind: str,
    ckpt_path: Path | None = None,
    exec_steps: int | None = None,
    action_delay_steps: int = 0,
    delay_compensation: bool = False,
    temporal_ensemble_m: float | None = None,
    crisp_gripper: bool = False,
    workers: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workers = max(1, min(int(workers), MAX_WORKERS_CAP))
    t0 = time.perf_counter()
    if workers == 1:
        _init_eval_worker(
            policy_kind, str(ckpt_path) if ckpt_path else None,
            exec_steps, action_delay_steps, delay_compensation, temporal_ensemble_m, crisp_gripper,
        )
        episodes = [_eval_worker_fn(c) for c in cases]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_eval_worker,
            initargs=(
                policy_kind, str(ckpt_path) if ckpt_path else None,
                exec_steps, action_delay_steps, delay_compensation, temporal_ensemble_m, crisp_gripper,
            ),
        ) as ex:
            episodes = list(ex.map(_eval_worker_fn, cases))
    wall_s = time.perf_counter() - t0
    summary = summarize_eval(
        episodes,
        policy_name=policy_name,
        policy_kind=policy_kind,
        ckpt_path=ckpt_path,
        workers=workers,
        wall_s=wall_s,
    )
    eff_exec = exec_steps if exec_steps is not None else 4
    summary["eval_control"] = {
        "exec_steps": eff_exec,
        "temporal_ensemble_m": temporal_ensemble_m,
        "crisp_gripper": bool(crisp_gripper),
        "replan_hz": round(scene.CONTROL_HZ / max(1, eff_exec), 2) if policy_kind == "bc" else scene.CONTROL_HZ,
        "action_delay_steps": int(action_delay_steps),
        "action_delay_ms": int(action_delay_steps) * 50,
        "delay_compensation": bool(delay_compensation),
    }
    return summary, episodes


def compare_dual_runs(
    sum1: dict[str, Any],
    eps1: list[dict[str, Any]],
    sum2: dict[str, Any],
    eps2: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare two independent evaluations on identical seeds for consistency."""
    assert len(eps1) == len(eps2)
    agree = 0
    max_pos_diff = 0.0
    mismatched_seeds: list[int] = []
    for e1, e2 in zip(eps1, eps2):
        assert e1["seed"] == e2["seed"]
        if e1["success"] == e2["success"]:
            agree += 1
        else:
            mismatched_seeds.append(e1["seed"])
        pos_diff = float(np.linalg.norm(
            np.asarray(e1["final_cube_pos"], dtype=float) - np.asarray(e2["final_cube_pos"], dtype=float)
        ))
        max_pos_diff = max(max_pos_diff, pos_diff)

    r1 = sum1["overall"]["success_pct"]
    r2 = sum2["overall"]["success_pct"]
    diff_pct = round(abs(r1 - r2), 4)
    id1 = sum1["by_family"]["T1_id_standard"]["success_rate"] * 100.0
    id2 = sum2["by_family"]["T1_id_standard"]["success_rate"] * 100.0

    return {
        "n_seeds": len(eps1),
        "run1_overall_pct": r1,
        "run2_overall_pct": r2,
        "overall_abs_diff_pct": diff_pct,
        "run1_t1_id_pct": round(id1, 2),
        "run2_t1_id_pct": round(id2, 2),
        "t1_id_abs_diff_pct": round(abs(id1 - id2), 4),
        "per_seed_agreement_rate": round(agree / max(1, len(eps1)), 6),
        "mismatched_seeds": mismatched_seeds,
        "max_final_cube_pos_diff_m": round(max_pos_diff, 8),
        "spike_kill_consistency_pass": diff_pct <= 20.0,
        "strict_exact_match": (agree == len(eps1)) and (max_pos_diff <= 1e-6),
    }
