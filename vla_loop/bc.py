"""Low-dimensional state Behavioral Cloning (BC) model and deterministic CPU trainer.

Key properties:
  - Strictly consumes episodes from Project D's content-addressed `rde.manifest/1`.
  - CPU-only deterministic training (capped at <= 4 threads).
  - Supports Action Chunking (chunk_len >= 1), delta/abs joint actions, and
    relative/absolute observation modes for clean ablations.
  - Saves full config snapshot + manifest version/content_digest inside checkpoint.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import features, manifest
from .paths import RAW_DIR, REPO_ROOT, serialized_path

MAX_THREADS_CAP = 4


def configure_determinism(seed: int, threads: int = 4) -> int:
    threads = max(1, min(int(threads), MAX_THREADS_CAP))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return threads


@dataclasses.dataclass
class BCTrainConfig:
    obs_mode: str = "relative"       # relative | absolute_only
    action_mode: str = "delta"       # delta | abs
    chunk_len: int = 8
    hidden_dim: int = 256
    epochs: int = 160
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    obs_noise_std: float = 0.003
    huber_beta: float = 0.05
    precision_phase_weight: float = 2.5
    gripper_loss_weight: float = 2.0
    max_episodes: int = 0            # 0 = use all kept episodes in manifest
    val_fraction: float = 0.10
    seed: int = 42
    threads: int = 4


PRECISION_PHASES = {"descend", "close_gripper", "place", "open_gripper"}


class MLPBCPolicy(nn.Module):
    """Lightweight 3-layer LayerNorm+SiLU MLP predicting a chunk of H x 8 actions."""

    def __init__(self, obs_dim: int, chunk_len: int = 8, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.chunk_len = chunk_len
        self.out_dim = chunk_len * 8
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, self.out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.chunk_len, 8)


def load_dataset_from_manifest(
    mf: dict[str, Any],
    episodes_root: Path,
    cfg: BCTrainConfig,
) -> dict[str, Any]:
    """Load (obs, action_chunk) pairs strictly from Project D manifest kept_episodes."""
    kept_list = list(mf["kept_episodes"])
    if cfg.max_episodes > 0:
        kept_list = kept_list[: cfg.max_episodes]
    if not kept_list:
        raise RuntimeError("manifest contains 0 kept episodes")

    ep_obs_list: list[np.ndarray] = []
    ep_act_list: list[np.ndarray] = []
    ep_w_list: list[np.ndarray] = []
    used_ids: list[str] = []

    for entry in kept_list:
        eid = entry["episode_id"]
        ep_dir = episodes_root / eid
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        steps_bytes = (ep_dir / "steps.jsonl").read_bytes()
        sha = hashlib.sha256(steps_bytes).hexdigest()
        if entry.get("steps_sha256") and sha != entry["steps_sha256"]:
            raise RuntimeError(f"manifest sha256 mismatch for {eid}: expected {entry['steps_sha256'][:12]}, got {sha[:12]}")

        rows = [json.loads(ln) for ln in steps_bytes.decode("utf-8").splitlines() if ln.strip()]
        target_xy = np.asarray(meta["objects"]["target"]["xy"], dtype=np.float32)
        n = len(rows)
        all_actions = np.asarray([r["action"] for r in rows], dtype=np.float32)  # (N, 8)

        obs_seq = []
        act_chunks = []
        w_seq = []
        prev_action = np.concatenate([np.asarray(rows[0]["qpos"][:7], dtype=np.float32), np.array([0.0], dtype=np.float32)])
        for t in range(n):
            obs_t = features.obs_from_step_row(rows[t], target_xy, prev_action, obs_mode=cfg.obs_mode)
            end = t + cfg.chunk_len
            if end <= n:
                chunk_raw = all_actions[t:end]
            else:
                pad = np.repeat(all_actions[-1:], end - n, axis=0)
                chunk_raw = np.vstack([all_actions[t:n], pad])
            chunk_enc = features.encode_action_chunk(
                chunk_raw,
                np.asarray(rows[t]["qpos"][:7], dtype=np.float32),
                action_mode=cfg.action_mode,
            )
            obs_seq.append(obs_t)
            act_chunks.append(chunk_enc)
            ph = str(rows[t].get("phase", ""))
            w_seq.append(cfg.precision_phase_weight if ph in PRECISION_PHASES else 1.0)
            prev_action = all_actions[t]

        ep_obs_list.append(np.stack(obs_seq, axis=0))
        ep_act_list.append(np.stack(act_chunks, axis=0))
        ep_w_list.append(np.asarray(w_seq, dtype=np.float32))
        used_ids.append(eid)

    # Deterministic episode-level train/val split
    n_eps = len(ep_obs_list)
    n_val = max(1, int(round(n_eps * cfg.val_fraction))) if n_eps >= 5 else 0
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(n_eps).tolist()
    val_idx = set(perm[:n_val])
    tr_idx = [i for i in range(n_eps) if i not in val_idx]
    va_idx = sorted(val_idx)

    X_tr = np.concatenate([ep_obs_list[i] for i in tr_idx], axis=0)
    Y_tr = np.concatenate([ep_act_list[i] for i in tr_idx], axis=0)
    W_tr = np.concatenate([ep_w_list[i] for i in tr_idx], axis=0)
    X_va = np.concatenate([ep_obs_list[i] for i in va_idx], axis=0) if va_idx else X_tr[:1]
    Y_va = np.concatenate([ep_act_list[i] for i in va_idx], axis=0) if va_idx else Y_tr[:1]

    obs_mean = X_tr.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(X_tr.std(axis=0), 1e-3).astype(np.float32)
    act_mean = np.zeros(8, dtype=np.float32)
    act_std = np.ones(8, dtype=np.float32)
    act_mean[:7] = Y_tr[:, :, :7].mean(axis=(0, 1)).astype(np.float32)
    act_std[:7] = np.maximum(Y_tr[:, :, :7].std(axis=(0, 1)), 1e-3).astype(np.float32)

    return {
        "X_tr": X_tr,
        "Y_tr": Y_tr,
        "W_tr": W_tr,
        "X_va": X_va,
        "Y_va": Y_va,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "n_episodes_used": n_eps,
        "train_episodes": [used_ids[i] for i in tr_idx],
        "val_episodes": [used_ids[i] for i in va_idx],
    }


def train_bc(
    cfg: BCTrainConfig,
    *,
    manifest_path: Path | None = None,
    episodes_root: Path = RAW_DIR / "episodes",
    out_dir: Path = REPO_ROOT / "outputs" / "checkpoints" / "bc_default",
) -> dict[str, Any]:
    threads = configure_determinism(cfg.seed, cfg.threads)
    t0 = time.perf_counter()

    if manifest_path is not None:
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        mf = manifest.load_latest_manifest()

    ds = load_dataset_from_manifest(mf, episodes_root, cfg)
    obs_mean = ds["obs_mean"]
    obs_std = ds["obs_std"]
    act_mean = ds["act_mean"]
    act_std = ds["act_std"]

    X_tr = torch.from_numpy((ds["X_tr"] - obs_mean) / obs_std)
    Y_tr = torch.from_numpy((ds["Y_tr"] - act_mean[None, None, :]) / act_std[None, None, :])
    W_tr = torch.from_numpy(ds["W_tr"])
    X_va = torch.from_numpy((ds["X_va"] - obs_mean) / obs_std)
    Y_va = torch.from_numpy((ds["Y_va"] - act_mean[None, None, :]) / act_std[None, None, :])

    obs_dim = int(X_tr.shape[1])
    model = MLPBCPolicy(obs_dim=obs_dim, chunk_len=cfg.chunk_len, hidden_dim=cfg.hidden_dim)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)
    loss_fn = nn.SmoothL1Loss(beta=cfg.huber_beta, reduction="none")

    n_tr = X_tr.shape[0]
    gen = torch.Generator().manual_seed(cfg.seed)
    best_val = float("inf")
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        tr_loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb = X_tr[idx]
            yb = Y_tr[idx]
            wb = W_tr[idx]
            if cfg.obs_noise_std > 0.0:
                xb = xb + torch.randn(xb.shape, generator=gen) * cfg.obs_noise_std
            pred = model(xb)
            loss_arm_per = loss_fn(pred[:, :, :7], yb[:, :, :7]).mean(dim=(1, 2))
            loss_grip_per = loss_fn(pred[:, :, 7], yb[:, :, 7]).mean(dim=1)
            loss = ((loss_arm_per + cfg.gripper_loss_weight * loss_grip_per) * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_va)
            v_arm = float(loss_fn(vp[:, :, :7], Y_va[:, :, :7]).mean().item())
            v_grip = float(loss_fn(vp[:, :, 7], Y_va[:, :, 7]).mean().item())
            v_loss = v_arm + cfg.gripper_loss_weight * v_grip
            # Unnormalized first-step joint MAE (rad) and gripper accuracy
            vp_un = vp[:, 0, :7] * torch.from_numpy(act_std[:7]) + torch.from_numpy(act_mean[:7])
            vy_un = Y_va[:, 0, :7] * torch.from_numpy(act_std[:7]) + torch.from_numpy(act_mean[:7])
            val_joint_mae = float((vp_un - vy_un).abs().mean().item())
            val_grip_acc = float(((vp[:, 0, 7] > 0.5) == (Y_va[:, 0, 7] > 0.5)).float().mean().item())

        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, cfg.epochs // 4, cfg.epochs // 2, cfg.epochs):
            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss_sum / max(1, n_batches), 6),
                "val_loss": round(v_loss, 6),
                "val_joint_mae_rad": round(val_joint_mae, 5),
                "val_grip_acc": round(val_grip_acc, 4),
            })

    assert best_state is not None
    model.load_state_dict(best_state)
    wall_s = round(time.perf_counter() - t0, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "policy.pt"
    payload = {
        "schema": "bc_ckpt_v1",
        "config": dataclasses.asdict(cfg),
        "obs_dim": obs_dim,
        "n_params": n_params,
        "manifest": {
            "version": mf["version"],
            "content_digest": mf["content_digest"],
            "n_episodes_used": ds["n_episodes_used"],
            "n_train_episodes": len(ds["train_episodes"]),
            "n_val_episodes": len(ds["val_episodes"]),
            "n_train_steps": int(ds["X_tr"].shape[0]),
            "n_val_steps": int(ds["X_va"].shape[0]),
        },
        "norm": {
            "obs_mean": obs_mean.tolist(),
            "obs_std": obs_std.tolist(),
            "act_mean": act_mean.tolist(),
            "act_std": act_std.tolist(),
        },
        "state_dict": best_state,
    }
    torch.save(payload, ckpt_path)
    ckpt_sha = manifest.file_digest(ckpt_path)

    summary = {
        "checkpoint": serialized_path(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "git_commit": manifest.git_commit(),
        "torch_version": torch.__version__,
        "threads": threads,
        "n_params": n_params,
        "obs_dim": obs_dim,
        "config": dataclasses.asdict(cfg),
        "manifest": payload["manifest"],
        "best_val_loss": round(best_val, 6),
        "final_metrics": history[-1],
        "history": history,
        "train_wall_s": wall_s,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class LoadedBCPolicy:
    """Deterministic inference wrapper for a saved `bc_ckpt_v1` checkpoint."""

    def __init__(self, ckpt_path: Path, threads: int = 1):
        torch.set_num_threads(max(1, min(threads, MAX_THREADS_CAP)))
        self.ckpt_path = Path(ckpt_path)
        self.ckpt_sha256 = manifest.file_digest(self.ckpt_path)
        payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        self.cfg = payload["config"]
        self.manifest_info = payload["manifest"]
        self.obs_dim = int(payload["obs_dim"])
        self.chunk_len = int(self.cfg["chunk_len"])
        self.obs_mode = str(self.cfg["obs_mode"])
        self.action_mode = str(self.cfg["action_mode"])
        self.obs_mean = np.asarray(payload["norm"]["obs_mean"], dtype=np.float32)
        self.obs_std = np.asarray(payload["norm"]["obs_std"], dtype=np.float32)
        self.act_mean = np.asarray(payload["norm"]["act_mean"], dtype=np.float32)
        self.act_std = np.asarray(payload["norm"]["act_std"], dtype=np.float32)

        self.model = MLPBCPolicy(
            obs_dim=self.obs_dim,
            chunk_len=self.chunk_len,
            hidden_dim=int(self.cfg["hidden_dim"]),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_chunk(
        self,
        obs: np.ndarray,
        qpos_arm_cur: np.ndarray,
        joint_limits: np.ndarray | None = None,
    ) -> np.ndarray:
        x = (obs.astype(np.float32) - self.obs_mean) / self.obs_std
        t = torch.from_numpy(x[None, :])
        y_norm = self.model(t).numpy()[0]  # (H, 8)
        y_enc = y_norm * self.act_std[None, :] + self.act_mean[None, :]
        return features.decode_action_chunk(
            y_enc, qpos_arm_cur, action_mode=self.action_mode, joint_limits=joint_limits
        )
