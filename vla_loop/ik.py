"""Damped least-squares inverse kinematics on the 7 Panda arm joints.

The end-effector frame is the `hand` body. Its local +z is the approach axis
(fingers stick out along +z) and its local y is the finger opening axis, so a
top-down grasp means R_hand maps +z to world -z.

This is *scripted* data collection: the "expert" is an analytic IK + Cartesian
servo, not a human operator and not a trained policy. Everything it does is
deterministic given the config and the seed.
"""
from __future__ import annotations

import numpy as np
import mujoco


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z). Kept local to avoid scipy."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def topdown_rotation(yaw_deg: float = 0.0) -> np.ndarray:
    """Hand frame with +z pointing down (-world z) and gripper opening along y."""
    base = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ base


def orientation_error(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    e = np.zeros(3)
    for i in range(3):
        e += np.cross(R_cur[:, i], R_tgt[:, i])
    return 0.5 * e


def solve(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hand_body_id: int,
    p_target: np.ndarray,
    R_target: np.ndarray,
    q_seed: np.ndarray,
    *,
    iters: int = 120,
    damping: float = 0.04,
    max_step: float = 0.2,
    tol_pos: float = 0.004,
    tol_rot: float = 0.03,
) -> tuple[np.ndarray, dict]:
    """Solve joint angles so that the `hand` body reaches (p_target, R_target)."""
    q = np.array(q_seed, dtype=float)[:7].copy()
    lo = model.jnt_range[:7, 0]
    hi = model.jnt_range[:7, 1]

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    best = (np.inf, q.copy())

    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        p = data.xpos[hand_body_id].copy()
        R = data.xmat[hand_body_id].reshape(3, 3)

        e_pos = p_target - p
        e_rot = orientation_error(R, R_target)
        err = np.concatenate([e_pos, e_rot])
        n_pos, n_rot = np.linalg.norm(e_pos), np.linalg.norm(e_rot)
        if n_pos + n_rot < best[0]:
            best = (n_pos + n_rot, q.copy())
        if n_pos < tol_pos and n_rot < tol_rot:
            return q, {"pos_err": float(n_pos), "rot_err": float(n_rot), "iters": _ + 1}

        mujoco.mj_jac(model, data, jacp, jacr, p, hand_body_id)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        A = J @ J.T + (damping**2) * np.eye(6)
        dq = J.T @ np.linalg.solve(A, err)
        n = np.linalg.norm(dq)
        if n > max_step:
            dq *= max_step / n
        q = np.clip(q + dq, lo, hi)

    data.qpos[:7] = best[1]
    mujoco.mj_forward(model, data)
    p = data.xpos[hand_body_id].copy()
    R = data.xmat[hand_body_id].reshape(3, 3)
    return best[1], {
        "pos_err": float(np.linalg.norm(p_target - p)),
        "rot_err": float(np.linalg.norm(orientation_error(R, R_target))),
        "iters": iters,
        "converged": False,
    }
