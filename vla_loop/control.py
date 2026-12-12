"""Deterministic Cartesian DLS-IK scripted expert and environment reset helpers.

Used for low-dimensional state data collection and deterministic episode resets.
All controllers drive the exact same 8-D actuator interface (7 arm joint position
targets + 1 gripper actuator) that learned BC policies control at 20 Hz.
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import mujoco
import numpy as np

from . import ik, scene

GRASP_OFFSET = 0.10  # metres from `hand` body origin to finger contact centre
GRASP_POINT_OFFSET = GRASP_OFFSET
READY_GRASP_POS = np.array([0.36, 0.0, scene.TABLE_TOP_Z + 0.30], dtype=float)
SETTLE_CTRL_STEPS = 20  # 1.0 s settle at 20 Hz


@dataclasses.dataclass
class StepRecord:
    i: int
    t_sim: float
    t_wall: float
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    action: np.ndarray
    ee_pos: np.ndarray
    ee_quat: np.ndarray
    grasp_point: np.ndarray
    cube_pos: np.ndarray
    cube_quat: np.ndarray
    gripper: float
    phase: str


def approach_rotation(yaw_deg: float = 0.0) -> np.ndarray:
    return ik.topdown_rotation(yaw_deg)


def waypoints_for(
    cfg: scene.TaskConfig,
    cube_xy: np.ndarray,
    cube_z: float,
) -> dict[str, np.ndarray]:
    cx, cy = float(cube_xy[0]), float(cube_xy[1])
    tx, ty = float(cfg.target_xy[0]), float(cfg.target_xy[1])
    grasp_z = max(scene.TABLE_TOP_Z + 0.012, float(cube_z) - 0.004)
    place_z = scene.TABLE_TOP_Z + scene.CUBE_HALF_SIZE + 0.016
    hover_z = scene.TABLE_TOP_Z + 0.16
    lift_z = scene.TABLE_TOP_Z + 0.18
    return {
        "hover": np.array([cx, cy, hover_z], dtype=float),
        "grasp": np.array([cx, cy, grasp_z], dtype=float),
        "lift": np.array([cx, cy, lift_z], dtype=float),
        "above_target": np.array([tx, ty, lift_z], dtype=float),
        "place": np.array([tx, ty, place_z], dtype=float),
        "retreat": np.array([tx, ty, hover_z + 0.04], dtype=float),
    }


class Servo:
    """DLS-IK Cartesian servo driving the 7 Panda arm joints + parallel gripper."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, ids: dict):
        self.model = model
        self.data = data
        self.ids = ids
        self.ik_data = mujoco.MjData(model)
        self.q = data.qpos[:7].copy()
        self.gripper_cmd = float(scene.GRIPPER_OPEN)
        self.ik_stats: list[dict] = []

    def grasp_point(self) -> np.ndarray:
        p, R = scene.hand_pose(self.data, self.ids)
        return p + R @ np.array([0.0, 0.0, GRASP_POINT_OFFSET])

    def solve_ik(
        self,
        p_grasp_target: np.ndarray,
        R_target: np.ndarray,
        *,
        iters: int = 120,
    ) -> dict:
        p_hand = p_grasp_target - R_target @ np.array([0.0, 0.0, GRASP_POINT_OFFSET])
        self.ik_data.qpos[:] = self.data.qpos
        q_sol, diag = ik.solve(
            self.model,
            self.ik_data,
            self.ids["hand_body_id"],
            p_hand,
            R_target,
            self.q,
            iters=iters,
        )
        self.q = q_sol
        self.ik_stats.append(diag)
        return diag

    def send(self) -> None:
        self.data.ctrl[:7] = self.q
        self.data.ctrl[self.ids["gripper_actuator_id"]] = self.gripper_cmd

    def step(self, n_physics: int = scene.DECIMATION) -> None:
        for _ in range(n_physics):
            mujoco.mj_step(self.model, self.data)


def reset_to_ready(model: mujoco.MjModel, data: mujoco.MjData, ids: dict) -> Servo:
    """Deterministic reset protocol shared by data collection, replay, and eval harness."""
    mujoco.mj_resetData(model, data)
    if model.nkey > 0:
        data.qpos[:7] = model.key_qpos[0][:7]
    for fj in ids["finger_joint_ids"]:
        data.qpos[fj] = 0.04
    mujoco.mj_forward(model, data)

    servo = Servo(model, data, ids)
    R = approach_rotation(0.0)
    servo.solve_ik(READY_GRASP_POS, R, iters=200)
    data.qpos[:7] = servo.q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    servo.q = data.qpos[:7].copy()
    servo.gripper_cmd = float(scene.GRIPPER_OPEN)
    servo.send()
    for _ in range(SETTLE_CTRL_STEPS):
        servo.step(scene.DECIMATION)
    return servo


def cartesian_segment(
    servo: Servo,
    p_start: np.ndarray,
    p_end: np.ndarray,
    R_target: np.ndarray,
    *,
    speed: float,
    on_step: Callable[[str], None],
    phase: str = "move",
    pos_tol: float = 0.004,
    max_steps: int = 160,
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
        servo.send()
        servo.step(scene.DECIMATION)
        on_step(phase)

    for _ in range(min(10, max(0, max_steps - n_interp))):
        if float(np.linalg.norm(servo.grasp_point() - p_end)) <= pos_tol:
            break
        servo.solve_ik(p_end, R_target)
        servo.send()
        servo.step(scene.DECIMATION)
        on_step(phase)


def gripper_segment(
    servo: Servo,
    target_cmd: float,
    *,
    n: int,
    hold: int,
    on_step: Callable[[str], None],
    phase: str = "gripper",
) -> None:
    start_cmd = float(servo.gripper_cmd)
    for k in range(1, max(1, n) + 1):
        servo.gripper_cmd = start_cmd + (target_cmd - start_cmd) * (k / max(1, n))
        servo.send()
        servo.step(scene.DECIMATION)
        on_step(phase)
    servo.gripper_cmd = float(target_cmd)
    for _ in range(max(0, hold)):
        servo.send()
        servo.step(scene.DECIMATION)
        on_step(phase)
