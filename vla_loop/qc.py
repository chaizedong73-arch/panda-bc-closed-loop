"""Single-episode hard QC gate + fault-injection self-test (low-dim state BC).

Checks 5 categories:
  1. Integrity & schema (meta/steps presence, SHA-256, vector lengths, finite values)
  2. Dropped steps & index order (i == 0..N-1, dt_sim <= 1.5 * expected_dt)
  3. Timestamps & time drift (sim monotonicity, |dt_sim - 0.05| <= tol, wall stall)
  4. Coordinate frames & kinematics (unit quaternions, grasp_point frame, joint/workspace bounds)
  5. Abnormal trajectories (joint/action/EE/cube jumps, cube drop, lift & final task sanity)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class QCThresholds:
    min_steps: int = 40
    max_steps: int = 400
    sim_dt_tol_s: float = 1e-4
    sim_drop_factor: float = 1.5
    max_wall_step_s: float = 2.0
    quat_norm_tol: float = 1e-3
    grasp_frame_tol_m: float = 1.5e-3
    joint_limit_slack_rad: float = 0.02
    max_dq_step_rad: float = 0.25
    max_dact_step_rad: float = 0.30
    max_dee_step_m: float = 0.04
    max_dcube_step_m: float = 0.05
    min_lift_z_m: float = 0.08
    min_release_opening_m: float = 0.03

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QCThresholds":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _is_all_finite(obj: Any) -> bool:
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_is_all_finite(v) for v in obj)
    return True


def _pct(arr: np.ndarray, q: float) -> float:
    finite = arr[np.isfinite(arr)]
    return round(float(np.percentile(finite, q)), 6) if finite.size else 0.0


def inspect_episode(ep_dir: Path, thr: QCThresholds = QCThresholds()) -> dict[str, Any]:
    """Run all QC gates on a single episode directory."""
    issues: list[dict[str, Any]] = []

    def fail(code: str, detail: str, step: int | None = None) -> None:
        item: dict[str, Any] = {"code": code, "detail": detail}
        if step is not None:
            item["step"] = step
        issues.append(item)

    meta_path = ep_dir / "meta.json"
    steps_path = ep_dir / "steps.jsonl"
    if not meta_path.is_file():
        fail("MISSING_META", f"missing {meta_path}")
        return {"episode_id": ep_dir.name, "passed": False, "issues": issues, "metrics": {}}
    if not steps_path.is_file():
        fail("MISSING_STEPS", f"missing {steps_path}")
        return {"episode_id": ep_dir.name, "passed": False, "issues": issues, "metrics": {}}

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        fail("CORRUPT_META", str(exc))
        return {"episode_id": ep_dir.name, "passed": False, "issues": issues, "metrics": {}}

    raw_bytes = steps_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = meta.get("files", {}).get("steps_sha256")
    if expected_sha and actual_sha != expected_sha:
        fail("CHECKSUM_MISMATCH", f"expected={expected_sha[:12]} actual={actual_sha[:12]}")

    steps: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            steps.append(json.loads(line))
        except Exception as exc:  # noqa: BLE001
            fail("CORRUPT_STEP_JSON", f"line {lineno}: {exc}")

    n = len(steps)
    if meta.get("n_steps") != n:
        fail("STEP_COUNT_MISMATCH", f"meta.n_steps={meta.get('n_steps')} actual={n}")
    if n < thr.min_steps or n > thr.max_steps:
        fail("EPISODE_LENGTH_ANOMALY", f"n_steps={n} outside [{thr.min_steps}, {thr.max_steps}]")
    if n < 2:
        return {
            "episode_id": meta.get("episode_id", ep_dir.name),
            "passed": False,
            "issues": issues,
            "metrics": {"n_steps": n},
        }

    # --- 1) Frame metadata check ------------------------------------------
    frames = meta.get("frames", {})
    for fkey in ("world", "robot_base", "ee", "grasp_point", "object"):
        if fkey not in frames:
            fail("MISSING_FRAME_META", f"frames.{fkey} missing")

    vec_lens = {
        "qpos": 16,
        "qvel": 15,
        "ctrl": 8,
        "action": 8,
        "ee_pos": 3,
        "ee_quat_wxyz": 4,
        "grasp_point": 3,
        "cube_pos": 3,
        "cube_quat_wxyz": 4,
    }
    grasp_offset = float(meta.get("robot", {}).get("grasp_point_offset_m", 0.10))
    jlim = np.asarray(meta["robot"]["joint_limits_rad"], dtype=float)
    ws = meta.get("workspace_bounds", {})
    table_top_z = float(meta.get("objects", {}).get("table", {}).get("top_z", 0.0))

    t_sim = np.zeros(n, dtype=float)
    t_rel_sim = np.zeros(n, dtype=float)
    t_wall = np.zeros(n, dtype=float)
    t_unix = np.zeros(n, dtype=float)
    qpos_arm = np.zeros((n, 7), dtype=float)
    action = np.zeros((n, 8), dtype=float)
    ee_pos = np.zeros((n, 3), dtype=float)
    grasp_pt = np.zeros((n, 3), dtype=float)
    cube_pos = np.zeros((n, 3), dtype=float)
    gripper = np.zeros(n, dtype=float)
    phases: dict[str, int] = {}

    max_grasp_frame_err = 0.0
    max_quat_err = 0.0

    for k, row in enumerate(steps):
        if row.get("i") != k:
            fail("INDEX_GAP_OR_ORDER", f"expected i={k}, got {row.get('i')}", step=k)

        for key, expected_len in vec_lens.items():
            val = row.get(key)
            if not isinstance(val, list) or len(val) != expected_len:
                fail("SCHEMA_SHAPE_MISMATCH", f"{key} expected len {expected_len}", step=k)
                continue
            if not _is_all_finite(val):
                fail("NON_FINITE_VALUE", f"{key} contains NaN/Inf", step=k)

        for s_key in ("t_sim", "t_rel_sim", "t_wall", "t_unix", "gripper"):
            v = row.get(s_key)
            if v is None or not _is_all_finite(v):
                fail("NON_FINITE_VALUE", f"{s_key} missing or non-finite", step=k)

        t_sim[k] = float(row.get("t_sim", np.nan))
        t_rel_sim[k] = float(row.get("t_rel_sim", np.nan))
        t_wall[k] = float(row.get("t_wall", np.nan))
        t_unix[k] = float(row.get("t_unix", np.nan))
        qpos_arm[k] = np.asarray(row["qpos"][:7], dtype=float)
        action[k] = np.asarray(row["action"], dtype=float)
        ee_pos[k] = np.asarray(row["ee_pos"], dtype=float)
        grasp_pt[k] = np.asarray(row["grasp_point"], dtype=float)
        cube_pos[k] = np.asarray(row["cube_pos"], dtype=float)
        gripper[k] = float(row["gripper"])
        ph = str(row.get("phase", "unknown"))
        phases[ph] = phases.get(ph, 0) + 1

        ee_q = np.asarray(row["ee_quat_wxyz"], dtype=float)
        cube_q = np.asarray(row["cube_quat_wxyz"], dtype=float)
        q_err = max(abs(float(np.linalg.norm(ee_q)) - 1.0), abs(float(np.linalg.norm(cube_q)) - 1.0))
        max_quat_err = max(max_quat_err, q_err)
        if q_err > thr.quat_norm_tol:
            fail("QUAT_NOT_UNIT", f"max quat norm err={q_err:.5f}", step=k)

        R_ee = quat_wxyz_to_rotmat(ee_q)
        recon_gp = ee_pos[k] + R_ee @ np.array([0.0, 0.0, grasp_offset])
        gp_err = float(np.linalg.norm(recon_gp - grasp_pt[k]))
        max_grasp_frame_err = max(max_grasp_frame_err, gp_err)
        if gp_err > thr.grasp_frame_tol_m:
            fail("GRASP_FRAME_MISMATCH", f"err={gp_err:.5f}m > {thr.grasp_frame_tol_m}m", step=k)

        if np.any(qpos_arm[k] < jlim[:, 0] - thr.joint_limit_slack_rad) or np.any(
            qpos_arm[k] > jlim[:, 1] + thr.joint_limit_slack_rad
        ):
            fail("JOINT_LIMIT_VIOLATION", "qpos[:7] outside joint_limits_rad", step=k)
        if (
            np.any(action[k, :7] < jlim[:, 0] - thr.joint_limit_slack_rad)
            or np.any(action[k, :7] > jlim[:, 1] + thr.joint_limit_slack_rad)
            or not (-0.01 <= action[k, 7] <= 1.01)
        ):
            fail("ACTION_RANGE_VIOLATION", "action out of valid range", step=k)
        if ws:
            z_lo, z_hi = ws["ee_z"]
            if not (z_lo <= grasp_pt[k, 2] <= z_hi):
                fail("EE_OUT_OF_WORKSPACE", f"grasp_point z={grasp_pt[k, 2]:.4f} outside {ws['ee_z']}", step=k)

    # --- 2) Timestamps & timing drift -------------------------------------
    expected_dt = float(meta["sim"].get("expected_step_dt", 1.0 / meta["sim"]["control_hz"]))
    dt_sim = np.diff(t_sim)
    dt_wall = np.diff(t_wall)
    dt_unix = np.diff(t_unix)

    if np.any(dt_sim <= 0) or np.any(~np.isfinite(dt_sim)):
        bad_idx = int(np.where((dt_sim <= 0) | (~np.isfinite(dt_sim)))[0][0]) + 1
        fail("SIM_TIME_NON_MONOTONIC", f"dt_sim={dt_sim[bad_idx - 1]:.6f}", step=bad_idx)
    else:
        sim_err = np.abs(dt_sim - expected_dt)
        drop_mask = dt_sim > thr.sim_drop_factor * expected_dt
        if np.any(drop_mask):
            idx = int(np.where(drop_mask)[0][0]) + 1
            fail("DROPPED_SIM_STEP", f"dt_sim={dt_sim[idx - 1]:.6f}s (expected {expected_dt:.6f}s)", step=idx)
        drift_mask = sim_err > thr.sim_dt_tol_s
        if np.any(drift_mask):
            idx = int(np.where(drift_mask)[0][0]) + 1
            fail("SIM_TIME_DRIFT", f"max |dt_sim - {expected_dt}| = {float(sim_err.max()):.6f}s", step=idx)

    rel_err = np.abs((t_sim - t_sim[0]) - t_rel_sim)
    if np.any(rel_err > thr.sim_dt_tol_s) or np.any(~np.isfinite(rel_err)):
        fail("REL_TIME_MISMATCH", f"max |(t_sim-t_sim[0]) - t_rel_sim| = {float(np.nanmax(rel_err)):.6f}s")

    if np.any(dt_wall <= 0) or np.any(dt_unix <= 0):
        fail("WALL_TIME_NON_MONOTONIC", "t_wall or t_unix decreased/stalled")
    if dt_wall.size and float(np.nanmax(dt_wall)) > thr.max_wall_step_s:
        idx = int(np.nanargmax(dt_wall)) + 1
        fail("WALL_CLOCK_STALL", f"max dt_wall={float(np.nanmax(dt_wall)):.3f}s > {thr.max_wall_step_s}s", step=idx)

    # --- 3) Abnormal trajectory detection ---------------------------------
    dq_step = np.max(np.abs(np.diff(qpos_arm, axis=0)), axis=1)
    dact_step = np.max(np.abs(np.diff(action[:, :7], axis=0)), axis=1)
    dee_step = np.linalg.norm(np.diff(ee_pos, axis=0), axis=1)
    dcube_step = np.linalg.norm(np.diff(cube_pos, axis=0), axis=1)

    if float(np.nanmax(dq_step)) > thr.max_dq_step_rad:
        idx = int(np.nanargmax(dq_step)) + 1
        fail("JOINT_JUMP", f"max |dq|={float(np.nanmax(dq_step)):.4f} rad > {thr.max_dq_step_rad}", step=idx)
    if float(np.nanmax(dact_step)) > thr.max_dact_step_rad:
        idx = int(np.nanargmax(dact_step)) + 1
        fail("ACTION_JUMP", f"max |daction|={float(np.nanmax(dact_step)):.4f} rad > {thr.max_dact_step_rad}", step=idx)
    if float(np.nanmax(dee_step)) > thr.max_dee_step_m:
        idx = int(np.nanargmax(dee_step)) + 1
        fail("EE_TRAJECTORY_JUMP", f"max ||dee||={float(np.nanmax(dee_step)):.4f}m > {thr.max_dee_step_m}", step=idx)
    if float(np.nanmax(dcube_step)) > thr.max_dcube_step_m:
        idx = int(np.nanargmax(dcube_step)) + 1
        fail("CUBE_TELEPORT", f"max ||dcube||={float(np.nanmax(dcube_step)):.4f}m > {thr.max_dcube_step_m}", step=idx)

    min_cube_z = float(np.nanmin(cube_pos[:, 2]))
    max_cube_z = float(np.nanmax(cube_pos[:, 2]))
    task_name = str(meta.get("task", "pick_place_lowdim"))
    if min_cube_z < table_top_z - 0.01:
        fail("CUBE_DROPPED_OFF_TABLE", f"min cube_z={min_cube_z:.4f}m < {table_top_z - 0.01:.4f}m")

    target_xy = np.asarray(meta["objects"]["target"]["xy"], dtype=float)
    pos_tol = float(meta["success_criteria"]["pos_tolerance_m"])
    final_dist_xy = float(np.linalg.norm(cube_pos[-1, :2] - target_xy))
    if final_dist_xy > pos_tol:
        fail("TASK_TARGET_MISS", f"final dist_xy={final_dist_xy:.4f}m > {pos_tol}m")

    if task_name == "push_cube_lowdim":
        cube_disp = float(np.linalg.norm(cube_pos[-1, :2] - cube_pos[0, :2]))
        if cube_disp < 0.06:
            fail("CUBE_NOT_MOVED", f"cube displacement={cube_disp:.4f}m < 0.06m")
        if float(grasp_pt[-1, 2]) < 0.08:
            fail("EE_NOT_RETREATED", f"final grasp_z={float(grasp_pt[-1, 2]):.4f}m < 0.08m")
    else:
        if max_cube_z < table_top_z + thr.min_lift_z_m:
            fail("CUBE_NOT_LIFTED", f"max cube_z={max_cube_z:.4f}m < {table_top_z + thr.min_lift_z_m:.4f}m")
        if float(gripper[-1]) < thr.min_release_opening_m:
            fail("TASK_NOT_RELEASED", f"final gripper={float(gripper[-1]):.4f}m < {thr.min_release_opening_m}m")

    recorded_wall = float(meta.get("recorded_wall_s", max(float(t_wall[-1]), 1e-6)))
    sim_dur = float(t_sim[-1] - t_sim[0])

    metrics = {
        "n_steps": n,
        "duration_sim_s": round(sim_dur, 4),
        "recorded_wall_s": round(recorded_wall, 4),
        "rtf_sim_over_wall": round(sim_dur / max(recorded_wall, 1e-6), 2),
        "dt_sim_expected_s": expected_dt,
        "dt_sim_max_abs_err_s": round(float(np.nanmax(np.abs(dt_sim - expected_dt))), 8),
        "dt_wall_p50_ms": round(_pct(dt_wall * 1000.0, 50), 3),
        "dt_wall_p95_ms": round(_pct(dt_wall * 1000.0, 95), 3),
        "dt_wall_max_ms": round(float(np.nanmax(dt_wall) * 1000.0), 3),
        "max_dq_step_rad": round(float(np.nanmax(dq_step)), 5),
        "max_dact_step_rad": round(float(np.nanmax(dact_step)), 5),
        "max_dee_step_m": round(float(np.nanmax(dee_step)), 5),
        "max_dcube_step_m": round(float(np.nanmax(dcube_step)), 5),
        "max_grasp_frame_err_m": round(max_grasp_frame_err, 6),
        "max_quat_err": round(max_quat_err, 6),
        "cube_max_z_m": round(max_cube_z, 4),
        "final_dist_xy_m": round(final_dist_xy, 4),
        "phases": phases,
        "steps_sha256": actual_sha,
    }
    return {
        "episode_id": meta.get("episode_id", ep_dir.name),
        "seed": meta.get("seed"),
        "passed": len(issues) == 0,
        "n_issues": len(issues),
        "issues": issues,
        "reason_codes": sorted({iss["code"] for iss in issues}),
        "metrics": metrics,
        "action_array": action,
    }


def run_fault_injection_self_test(clean_ep_dir: Path, thr: QCThresholds = QCThresholds()) -> dict[str, Any]:
    """Inject 7 synthetic faults into a clean episode and assert QC catches every one."""
    base = inspect_episode(clean_ep_dir, thr)
    if not base["passed"]:
        raise RuntimeError(f"self-test requires a clean episode, but {clean_ep_dir} failed: {base['issues']}")

    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="qc_selftest_") as base_td:
        staged = Path(base_td) / clean_ep_dir.name
        shutil.copytree(clean_ep_dir, staged)

        def _run_case(name: str, expected_codes: set[str], mutator) -> None:
            with tempfile.TemporaryDirectory(prefix=f"qc_fault_{name}_") as td:
                dst = Path(td) / clean_ep_dir.name
                shutil.copytree(staged, dst)
                mutator(dst)
                res = inspect_episode(dst, thr)
                got = set(res.get("reason_codes", []))
                caught = (not res["passed"]) and expected_codes.issubset(got)
                cases.append({
                    "fault": name,
                    "expected_codes": sorted(expected_codes),
                    "detected_codes": sorted(got),
                    "caught": caught,
                })

        def _rewrite(ep: Path, fn, update_meta: bool = True) -> None:
            p = ep / "steps.jsonl"
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rows = fn(rows)
            raw = ("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n").encode("utf-8")
            p.write_bytes(raw)
            if update_meta:
                mp = ep / "meta.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["n_steps"] = len(rows)
                m["files"]["steps_sha256"] = hashlib.sha256(raw).hexdigest()
                mp.write_text(json.dumps(m, indent=2), encoding="utf-8")

        _run_case(
            "dropped_frame",
            {"INDEX_GAP_OR_ORDER", "DROPPED_SIM_STEP"},
            lambda ep: _rewrite(ep, lambda rows: rows[:20] + rows[21:]),
        )

        def _drift(rows):
            rows[30]["t_sim"] = round(rows[30]["t_sim"] + 0.015, 6)
            return rows

        _run_case("sim_time_drift", {"SIM_TIME_DRIFT", "REL_TIME_MISMATCH"}, lambda ep: _rewrite(ep, _drift))

        def _ee_jump(rows):
            rows[25]["ee_pos"][0] = round(rows[25]["ee_pos"][0] + 0.15, 6)
            return rows

        _run_case("ee_trajectory_jump", {"EE_TRAJECTORY_JUMP", "GRASP_FRAME_MISMATCH"}, lambda ep: _rewrite(ep, _ee_jump))

        def _nan_qpos(rows):
            rows[15]["qpos"][0] = float("nan")
            return rows

        _run_case("nan_state", {"NON_FINITE_VALUE"}, lambda ep: _rewrite(ep, _nan_qpos))

        def _cube_tp(rows):
            rows[40]["cube_pos"][2] = round(rows[40]["cube_pos"][2] + 0.20, 6)
            return rows

        _run_case("cube_teleport", {"CUBE_TELEPORT"}, lambda ep: _rewrite(ep, _cube_tp))

        def _joint_jump(rows):
            rows[18]["qpos"][0] = round(rows[18]["qpos"][0] + 0.60, 6)
            return rows

        _run_case("joint_jump", {"JOINT_JUMP"}, lambda ep: _rewrite(ep, _joint_jump))

        def _tamper(ep: Path) -> None:
            p = ep / "steps.jsonl"
            p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")

        _run_case("checksum_tamper", {"CHECKSUM_MISMATCH"}, _tamper)

    return {
        "all_caught": all(c["caught"] for c in cases),
        "n_cases": len(cases),
        "n_caught": sum(1 for c in cases if c["caught"]),
        "cases": cases,
    }
