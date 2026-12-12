"""One-off scene/IK probe (kept in the repo because it documents the geometry).

    python scripts/01_probe_scene.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402

from vla_loop import ik, scene  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "probe"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = scene.TaskConfig()
    model, data, xml = scene.load_model(cfg)
    ids = scene.named_indices(model)
    mujoco.mj_forward(model, data)

    info = {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "joint_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)],
        "arm_joint_range": model.jnt_range[:7].tolist(),
        "timestep": float(model.opt.timestep),
        "hand_pos_home": data.xpos[ids["hand_body_id"]].tolist(),
        "cube_pos": scene.cube_pose(data, ids)[0].tolist(),
        "gripper_opening": scene.gripper_opening(data, ids),
    }
    for name in ("left_finger", "right_finger"):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        info[f"{name}_pos"] = data.xpos[b].tolist()

    # --- render check -------------------------------------------------------
    r = mujoco.Renderer(model, scene.IMAGE_SIZE, scene.IMAGE_SIZE)
    for cam in scene.CAMERAS:
        r.update_scene(data, camera=cam)
        img = r.render()
        from PIL import Image

        Image.fromarray(img).save(OUT / f"probe_{cam}.png")
        info[f"render_{cam}"] = {"shape": list(img.shape), "mean": float(img.mean())}
    r.close()

    # --- IK check -----------------------------------------------------------
    R_target = ik.topdown_rotation(0.0)
    cube_p, _ = scene.cube_pose(data, ids)
    tests = {}
    for label, dz in (("hover_12cm", 0.12), ("grasp", 0.0)):
        # IK drives the *hand* body; the grasp point sits 10 cm along +z_hand
        p_hand_target = cube_p + np.array([0.0, 0.0, dz])
        p_hand_target = p_hand_target - R_target @ np.array([0.0, 0.0, 0.10])
        q, diag = ik.solve(model, data, ids["hand_body_id"], p_hand_target, R_target, model.key_qpos[0][:7])
        tests[label] = diag | {"q": q.tolist()}
    info["ik"] = tests

    print(json.dumps(info, indent=2))
    (OUT / "probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
