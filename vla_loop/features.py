"""Shared low-dimensional state feature extractor for BC training and eval harness.

Keeping feature construction in one module guarantees zero train/eval skew.
"""
from __future__ import annotations

import numpy as np


def build_obs_vector(
    *,
    qpos_arm: np.ndarray,
    qvel_arm: np.ndarray,
    gripper: float,
    ee_pos: np.ndarray,
    grasp_point: np.ndarray,
    cube_pos: np.ndarray,
    target_xy: np.ndarray,
    prev_action: np.ndarray,
    obs_mode: str = "relative",
) -> np.ndarray:
    """Build deterministic float32 observation vector from raw low-dim state."""
    qpos_arm = np.asarray(qpos_arm, dtype=np.float32)
    qvel_arm = np.asarray(qvel_arm, dtype=np.float32)
    ee_pos = np.asarray(ee_pos, dtype=np.float32)
    grasp_point = np.asarray(grasp_point, dtype=np.float32)
    cube_pos = np.asarray(cube_pos, dtype=np.float32)
    target_xy = np.asarray(target_xy, dtype=np.float32)
    prev_action = np.asarray(prev_action, dtype=np.float32)
    g_arr = np.array([float(gripper)], dtype=np.float32)

    if obs_mode == "absolute_only":
        # 7 + 7 + 1 + 3 + 3 + 2 = 23-D (no explicit relative vectors or prev_action)
        return np.concatenate([qpos_arm, qvel_arm, g_arr, ee_pos, cube_pos, target_xy])

    if obs_mode == "relative":
        rel_cube_grasp = cube_pos - grasp_point               # 3-D
        rel_target_cube = target_xy - cube_pos[:2]            # 2-D
        rel_target_grasp = target_xy - grasp_point[:2]        # 2-D
        # 7 + 7 + 1 + 3 + 3 + 2 + 3 + 2 + 2 + 8 = 38-D
        return np.concatenate([
            qpos_arm,
            qvel_arm,
            g_arr,
            grasp_point,
            cube_pos,
            target_xy,
            rel_cube_grasp,
            rel_target_cube,
            rel_target_grasp,
            prev_action,
        ])

    raise ValueError(f"unknown obs_mode: {obs_mode!r}")


def obs_from_step_row(
    row: dict,
    target_xy: np.ndarray,
    prev_action: np.ndarray,
    obs_mode: str = "relative",
) -> np.ndarray:
    return build_obs_vector(
        qpos_arm=np.asarray(row["qpos"][:7], dtype=np.float32),
        qvel_arm=np.asarray(row["qvel"][:7], dtype=np.float32),
        gripper=float(row["gripper"]),
        ee_pos=np.asarray(row["ee_pos"], dtype=np.float32),
        grasp_point=np.asarray(row["grasp_point"], dtype=np.float32),
        cube_pos=np.asarray(row["cube_pos"], dtype=np.float32),
        target_xy=target_xy,
        prev_action=prev_action,
        obs_mode=obs_mode,
    )


def encode_action_chunk(
    actions: np.ndarray,
    qpos_arm_cur: np.ndarray,
    action_mode: str = "delta",
) -> np.ndarray:
    """Encode (H, 8) future actions into network target space."""
    out = np.asarray(actions, dtype=np.float32).copy()
    if action_mode == "delta":
        out[:, :7] = out[:, :7] - np.asarray(qpos_arm_cur, dtype=np.float32)[None, :]
    elif action_mode != "abs":
        raise ValueError(f"unknown action_mode: {action_mode!r}")
    return out


def decode_action_chunk(
    encoded: np.ndarray,
    qpos_arm_cur: np.ndarray,
    action_mode: str = "delta",
    joint_limits: np.ndarray | None = None,
) -> np.ndarray:
    """Decode (H, 8) network output back to executable 8-D actions."""
    out = np.asarray(encoded, dtype=np.float32).copy()
    if action_mode == "delta":
        out[:, :7] = out[:, :7] + np.asarray(qpos_arm_cur, dtype=np.float32)[None, :]
    elif action_mode != "abs":
        raise ValueError(f"unknown action_mode: {action_mode!r}")
    if joint_limits is not None:
        out[:, :7] = np.clip(out[:, :7], joint_limits[:, 0], joint_limits[:, 1])
    out[:, 7] = np.clip(out[:, 7], 0.0, 1.0)
    return out
