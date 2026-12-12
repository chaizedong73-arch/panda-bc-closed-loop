"""The pick-and-place scene used by every stage of the loop.

One MJCF scene, built from the official DeepMind Menagerie Franka Panda
(Apache-2.0, pinned commit) plus a table, one cube and one target marker.
Keeping a single scene definition is what makes collect / train / eval
comparable later: same model, same cameras, same success geometry.

Simulation contract (documented in README as well):
  * physics timestep        0.002 s   (panda.xml `implicitfast`)
  * control/policy rate     20 Hz     (decimation = 25 physics steps)
  * action                 [q1..q7 absolute joint position targets (rad),
                            gripper 0.0 = open ... 1.0 = closed]
  * world frame            right-handed, +z up, metres, origin = robot base
"""
from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from .paths import require_panda

PHYSICS_DT = 0.002
CONTROL_HZ = 20.0
DECIMATION = int(round((1.0 / CONTROL_HZ) / PHYSICS_DT))  # 25
CUBE_HALF_SIZE = 0.02
TABLE_TOP_Z = 0.0
TABLE_X0, TABLE_X1 = 0.06, 0.88
TABLE_HALF_Y = 0.52

# camera intrinsics are derived from fovy (square images) in `camera_info`
CAMERAS = {
    "front": dict(pos=(0.95, -0.85, 0.58), lookat=(0.44, -0.08, 0.08), up=(0, 0, 1), fovy=48.0),
    "top": dict(pos=(0.46, -0.06, 1.05), lookat=(0.46, -0.06, 0.0), up=(0, 1, 0), fovy=48.0),
}
IMAGE_SIZE = 128


def look_at_xyaxes(pos, lookat, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo camera `xyaxes`: x = right, y = up, viewing direction = -z (z = x cross y)."""
    pos = np.asarray(pos, dtype=float)
    f = np.asarray(lookat, dtype=float) - pos
    f /= np.linalg.norm(f)
    up = np.asarray(up, dtype=float)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-9:  # degenerate, pick another up
        x = np.cross(f, np.array([1.0, 0.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)  # right-handed: z = x cross y = -f, so -z = +f (looks at target)
    y /= np.linalg.norm(y)
    assert float(np.dot(np.cross(x, y), -f)) > 0.999
    return x, y

XML_TEMPLATE = """\
<mujoco model="vla_pick_place">
  <include file="{panda_xml}"/>
  <!-- NOTE: MuJoCo discards the included file's <compiler meshdir>, so an
       explicit absolute meshdir *after* the include is required; without it the
       Panda meshes are looked for next to panda.xml and compilation fails. -->
  <compiler angle="radian" meshdir="{panda_meshdir}"/>

  <statistic center="0.45 0 0.12" extent="1.1"/>

  <visual>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.20 0.20 0.22" specular="0.04 0.04 0.04"/>
    <global offwidth="256" offheight="256"/>
    <!-- CPU-only llvmpipe EGL: shadowsize=2048 costs ~1.7s/frame; disabling shadow map
         and MSAA keeps 128x128 offscreen rendering ~100x faster without changing geometry. -->
    <quality shadowsize="0" offsamples="0"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient"
             rgb1="0.52 0.58 0.64" rgb2="0.12 0.13 0.16" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.72 0.71 0.68" rgb2="0.62 0.61 0.58"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" texuniform="true" reflectance="0.02"/>
    <material name="cube_mat"   rgba="0.86 0.24 0.18 1"/>
    <material name="target_mat" rgba="0.16 0.55 0.85 1"/>
    <material name="floor_mat"  rgba="0.26 0.27 0.30 1"/>
  </asset>

  <worldbody>
    <light pos="0.45 -0.2 1.5" dir="0 0.15 -1" directional="true" castshadow="false" diffuse="0.55 0.55 0.55"/>
    <light pos="0.1 -0.8 0.8" castshadow="false" diffuse="0.20 0.20 0.20"/>
    <light pos="0.9 0.6 0.9" castshadow="false" diffuse="0.15 0.15 0.15"/>

    <geom name="floor" type="plane" pos="0 0 -0.07" size="4 4 0.1" material="floor_mat"/>
    <geom name="table" type="box" pos="{table_cx} 0 {table_cz}"
          size="{table_hx} {table_hy} 0.03" material="table_mat"
          friction="1.0 0.005 0.0001"/>

    <camera name="front" pos="{front_pos}" xyaxes="{front_axes}" fovy="{front_fovy}"/>
    <camera name="top"   pos="{top_pos}"   xyaxes="{top_axes}"   fovy="{top_fovy}"/>

    <body name="cube" pos="{cube_x} {cube_y} {cube_z}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{cube_half} {cube_half} {cube_half}"
            material="cube_mat" mass="0.08" friction="1.4 0.02 0.001" condim="4"/>
    </body>

    <geom name="target_marker" type="cylinder" pos="{target_x} {target_y} 0.0012"
          size="0.045 0.0012" material="target_mat" contype="0" conaffinity="0"/>

    <body name="target_body" pos="{target_x} {target_y} 0.0" mocap="false">
      <geom name="target_ring" type="cylinder" pos="0 0 0.0012" size="0.052 0.0012"
            rgba="0.16 0.55 0.85 0.35" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


@dataclasses.dataclass(frozen=True)
class TaskConfig:
    """One episode = one cube pose + one target pose + one language instruction."""

    cube_xy: tuple[float, float] = (0.45, 0.02)
    target_xy: tuple[float, float] = (0.52, -0.26)
    instruction: str | None = None

    @property
    def lang(self) -> str:
        if self.instruction:
            return self.instruction
        return "put the red cube on the blue target"


def build_xml(cfg: TaskConfig) -> str:
    cam = CAMERAS
    table_cx = (TABLE_X0 + TABLE_X1) / 2
    front_x, front_y = look_at_xyaxes(cam["front"]["pos"], cam["front"]["lookat"], cam["front"]["up"])
    top_x, top_y = look_at_xyaxes(cam["top"]["pos"], cam["top"]["lookat"], cam["top"]["up"])
    return XML_TEMPLATE.format(
        panda_xml=require_panda().as_posix(),
        panda_meshdir=(require_panda().parent / "assets").as_posix(),
        table_cx=f"{table_cx:.4f}",
        table_cz=f"{-0.03:.4f}",
        table_hx=f"{(TABLE_X1 - TABLE_X0) / 2:.4f}",
        table_hy=f"{TABLE_HALF_Y:.4f}",
        front_pos=" ".join(f"{v:.4f}" for v in cam["front"]["pos"]),
        front_axes=" ".join(
            f"{v:.4f}" for v in (*front_x, *front_y)
        ),
        front_fovy=f"{cam['front']['fovy']:.2f}",
        top_pos=" ".join(f"{v:.4f}" for v in cam["top"]["pos"]),
        top_axes=" ".join(f"{v:.4f}" for v in (*top_x, *top_y)),
        top_fovy=f"{cam['top']['fovy']:.2f}",
        cube_x=f"{cfg.cube_xy[0]:.4f}",
        cube_y=f"{cfg.cube_xy[1]:.4f}",
        cube_z=f"{TABLE_TOP_Z + CUBE_HALF_SIZE + 0.0005:.4f}",
        cube_half=f"{CUBE_HALF_SIZE:.4f}",
        target_x=f"{cfg.target_xy[0]:.4f}",
        target_y=f"{cfg.target_xy[1]:.4f}",
    )


def load_model(cfg: TaskConfig) -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    xml = build_xml(cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    return model, data, xml


# --------------------------------------------------------------------------- #
# name <-> index helpers (asserted once so a Menagerie update cannot silently
# reorder the action space underneath the dataset)
# --------------------------------------------------------------------------- #
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
ARM_ACTUATORS = [f"actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = "actuator8"
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0


def named_indices(model: mujoco.MjModel) -> dict:
    def idx(objtype: int, name: str) -> int:
        i = mujoco.mj_name2id(model, objtype, name)
        if i < 0:
            raise SystemExit(f"model is missing {name!r}")
        return i

    out = {
        "arm_joint_ids": [idx(mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS],
        "arm_actuator_ids": [idx(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS],
        "gripper_actuator_id": idx(mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR),
        "hand_body_id": idx(mujoco.mjtObj.mjOBJ_BODY, "hand"),
        "cube_body_id": idx(mujoco.mjtObj.mjOBJ_BODY, "cube"),
        "cube_joint_id": idx(mujoco.mjtObj.mjOBJ_JOINT, "cube_free"),
        "target_body_id": idx(mujoco.mjtObj.mjOBJ_BODY, "target_body"),
        "finger_joint_ids": [
            idx(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            idx(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ],
    }
    # guard: the first seven joint/actuator slots must be the arm, in order
    assert out["arm_joint_ids"] == list(range(7)), out["arm_joint_ids"]
    assert out["arm_actuator_ids"] == list(range(7)), out["arm_actuator_ids"]
    return out


def gripper_opening(data: mujoco.MjData, ids: dict) -> float:
    """Tendon length in metres: 0.0 = fully closed, 0.04 = fully open."""
    j1, j2 = ids["finger_joint_ids"]
    return float(0.5 * (data.qpos[j1] + data.qpos[j2]))


def cube_pose(data: mujoco.MjData, ids: dict) -> tuple[np.ndarray, np.ndarray]:
    body = ids["cube_body_id"]
    return data.xpos[body].copy(), data.xquat[body].copy()


def hand_pose(data: mujoco.MjData, ids: dict) -> tuple[np.ndarray, np.ndarray]:
    body = ids["hand_body_id"]
    return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()


def camera_info(model: mujoco.MjModel, data: mujoco.MjData, size: int) -> dict:
    """Pinhole intrinsics + 4x4 world->*camera* extrinsics (MuJoCo convention)."""
    mujoco.mj_forward(model, data)
    out = {}
    for name in CAMERAS:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        fovy = float(model.cam_fovy[cam_id])
        f = size / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
        R = data.cam_xmat[cam_id].reshape(3, 3).copy()  # camera->world rotation
        t = data.cam_xpos[cam_id].copy()
        E = np.eye(4)
        E[:3, :3] = R.T
        E[:3, 3] = -R.T @ t
        out[name] = {
            "width": size,
            "height": size,
            "fovy_deg": fovy,
            "K": [[f, 0.0, size / 2.0], [0.0, f, size / 2.0], [0.0, 0.0, 1.0]],
            "convention": "MuJoCo OpenGL: camera looks down -z, +x right, +y up; "
            "image row 0 = top (y is flipped relative to the pinhole K above).",
            "T_world_cam_4x4": E.tolist(),
            "T_cam_world_4x4": np.linalg.inv(E).tolist(),
        }
    return out


def workspace_bounds() -> dict:
    return {
        "table_top_z": TABLE_TOP_Z,
        "table_x": [TABLE_X0 + 0.02, TABLE_X1 - 0.02],
        "table_y": [-TABLE_HALF_Y + 0.02, TABLE_HALF_Y - 0.02],
        "ee_z": [TABLE_TOP_Z - 0.02, 0.75],
    }
