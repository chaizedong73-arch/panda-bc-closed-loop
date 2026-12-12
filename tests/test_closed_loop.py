"""Unit and integration test suite for the low-dim BC + MuJoCo closed-loop pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vla_loop import bc, collect, control, dedup, eval_harness, features, ik, manifest, push_task, qc, scene  # noqa: E402


def test_scene_and_ik_accuracy() -> None:
    cfg = scene.TaskConfig()
    model, data, _ = scene.load_model(cfg)
    ids = scene.named_indices(model)
    servo = control.reset_to_ready(model, data, ids)
    cube_p, _ = scene.cube_pose(data, ids)
    R = control.approach_rotation(0.0)
    diag_hover = servo.solve_ik(cube_p + np.array([0.0, 0.0, 0.12]), R)
    diag_grasp = servo.solve_ik(cube_p, R)
    assert diag_hover["pos_err"] < 0.004
    assert diag_grasp["pos_err"] < 0.004
    assert diag_grasp["rot_err"] < 0.01


def test_reset_to_ready_determinism() -> None:
    cfg = scene.TaskConfig(cube_xy=(0.44, 0.05), target_xy=(0.52, -0.22))
    m1, d1, _ = scene.load_model(cfg)
    id1 = scene.named_indices(m1)
    control.reset_to_ready(m1, d1, id1)
    m2, d2, _ = scene.load_model(cfg)
    id2 = scene.named_indices(m2)
    control.reset_to_ready(m2, d2, id2)
    assert np.array_equal(d1.qpos, d2.qpos)
    assert np.array_equal(d1.qvel, d2.qvel)
    assert np.array_equal(d1.xpos, d2.xpos)


def test_qc_7_fault_self_test_on_fresh_episode(tmp_path: Path) -> None:
    ep_dir = None
    for s in range(1002, 1020):
        cfg = collect.sample_task(np.random.default_rng(s))
        ep_id = f"ep_{s}"
        res = collect.run_episode(cfg, seed=s, episode_id=ep_id, out_root=tmp_path)
        if res["success"]:
            ep_dir = tmp_path / ep_id
            break
    assert ep_dir is not None, "Expected at least one clean scripted demo to succeed"
    st = qc.run_fault_injection_self_test(ep_dir)
    assert st["all_caught"] is True
    assert st["n_caught"] == 7


def test_project_d_dedup_and_manifest_determinism() -> None:
    rng = np.random.default_rng(7)
    traj_a = np.cumsum(rng.uniform(-0.02, 0.02, size=(60, 8)), axis=0)
    traj_a[:, 7] = np.clip(traj_a[:, 7], 0.0, 1.0)
    traj_b = traj_a.copy()  # exact dup
    traj_c = traj_a + 1e-4  # near dup (same quantized shingles)
    traj_d = np.cumsum(rng.uniform(-0.05, 0.05, size=(60, 8)), axis=0)
    traj_d[:, 7] = np.clip(traj_d[:, 7], 0.0, 1.0)

    recs = [
        {"episode_id": "ep_0001", "steps_sha256": "aaa", "action_array": traj_a, "seed": 1, "n_steps": 60},
        {"episode_id": "ep_0002", "steps_sha256": "aaa", "action_array": traj_b, "seed": 2, "n_steps": 60},
        {"episode_id": "ep_0003", "steps_sha256": "ccc", "action_array": traj_c, "seed": 3, "n_steps": 60},
        {"episode_id": "ep_0004", "steps_sha256": "ddd", "action_array": traj_d, "seed": 4, "n_steps": 60},
    ]
    dres = dedup.dedup_episodes(recs)
    assert dres.kept == ["ep_0001", "ep_0004"]
    assert dres.removed["ep_0002"].kind == "exact"
    assert dres.removed["ep_0003"].kind == "trajectory_near"

    rec_map = {r["episode_id"]: r for r in recs}
    common = dict(
        dataset={"name": "unit_test_ds"},
        config={"sha256": "0123456789abcdef"},
        counts={"raw": 4, "kept": 2, "rejected": 2},
        kept_ids=dres.kept,
        rejected={"ep_0002": ["DUP_EXACT"], "ep_0003": ["DUP_NEAR"]},
        records=rec_map,
        source_locks={"menagerie": "526cc497b7"},
    )
    m1 = manifest.build_manifest(**common, timing={"wall_s": 0.1}, runtime={"workers": 1})
    m2 = manifest.build_manifest(**common, timing={"wall_s": 9.9}, runtime={"workers": 4})
    assert m1["schema"] == "rde.manifest/1"
    assert m1["version"] == m2["version"]
    assert m1["content_digest"] == m2["content_digest"]


def test_features_shape_and_action_decode() -> None:
    obs = features.build_obs_vector(
        qpos_arm=np.zeros(7),
        qvel_arm=np.zeros(7),
        gripper=0.08,
        ee_pos=np.array([0.4, 0.0, 0.2]),
        grasp_point=np.array([0.4, 0.0, 0.1]),
        cube_pos=np.array([0.45, 0.0, 0.02]),
        target_xy=np.array([0.5, -0.2]),
        prev_action=np.zeros(8),
        obs_mode="relative",
    )
    assert obs.shape == (38,)
    assert np.all(np.isfinite(obs))


def test_pick_place_checkpoint_and_dual_run_determinism() -> None:
    ckpt = REPO_ROOT / "outputs" / "checkpoints" / "bc_v2_aligned_chunk8" / "policy.pt"
    assert ckpt.is_file()
    pol = bc.LoadedBCPolicy(ckpt, threads=1)
    assert sum(p.numel() for p in pol.model.parameters()) == 118208
    cases = eval_harness.build_fixed_eval_suite()[:2]
    r1 = [eval_harness.rollout_case(c, policy_kind="bc", loaded_policy=pol, exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True) for c in cases]
    r2 = [eval_harness.rollout_case(c, policy_kind="bc", loaded_policy=pol, exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True) for c in cases]
    for a, b in zip(r1, r2):
        assert a["success"] == b["success"]
        assert np.allclose(a["final_cube_pos"], b["final_cube_pos"], atol=1e-7)
    assert sum(int(x["success"]) for x in r1) >= 1


def test_push_cube_checkpoint_and_dual_run_determinism() -> None:
    ckpt = REPO_ROOT / "outputs" / "checkpoints" / "bc_push_chunk8" / "policy.pt"
    assert ckpt.is_file()
    pol = bc.LoadedBCPolicy(ckpt, threads=1)
    assert sum(p.numel() for p in pol.model.parameters()) == 118208
    cases = push_task.build_push_eval_suite()[:2]
    r1 = [push_task.rollout_push_case(c, policy_kind="bc", loaded_policy=pol, exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True) for c in cases]
    r2 = [push_task.rollout_push_case(c, policy_kind="bc", loaded_policy=pol, exec_steps=1, temporal_ensemble_m=0.05, crisp_gripper=True) for c in cases]
    for a, b in zip(r1, r2):
        assert a["success"] == b["success"]
        assert np.allclose(a["final_cube_pos"], b["final_cube_pos"], atol=1e-7)
    assert sum(int(x["success"]) for x in r1) >= 1


def test_delay_compensation_lookahead_runs_deterministically() -> None:
    ckpt = REPO_ROOT / "outputs" / "checkpoints" / "bc_v2_aligned_chunk8" / "policy.pt"
    pol = bc.LoadedBCPolicy(ckpt, threads=1)
    case = eval_harness.build_fixed_eval_suite()[0]
    a = eval_harness.rollout_case(
        case, policy_kind="bc", loaded_policy=pol,
        exec_steps=1, action_delay_steps=2, delay_compensation=True,
        temporal_ensemble_m=0.05, crisp_gripper=True,
    )
    b = eval_harness.rollout_case(
        case, policy_kind="bc", loaded_policy=pol,
        exec_steps=1, action_delay_steps=2, delay_compensation=True,
        temporal_ensemble_m=0.05, crisp_gripper=True,
    )
    assert a["success"] == b["success"]
    assert np.allclose(a["final_cube_pos"], b["final_cube_pos"], atol=1e-7)
