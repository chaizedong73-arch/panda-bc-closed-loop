"""Milestone 2 — train deterministic low-dim state BC policies (<= 4 CPU cores).

Usage:
    python scripts/05_train_bc.py --name bc_spike_n50 --max-episodes 50 --chunk-len 8 --obs-mode relative --threads 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_loop.bc import BCTrainConfig, train_bc  # noqa: E402
from vla_loop.paths import RAW_DIR, REPO_ROOT  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Train low-dim state BC policy bound to Project D manifest.")
    ap.add_argument("--name", type=str, default="bc_rel_chunk8_n79")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path (default: manifests/latest.json).")
    ap.add_argument("--episodes", type=Path, default=RAW_DIR / "episodes")
    ap.add_argument("--obs-mode", choices=("relative", "absolute_only"), default="relative")
    ap.add_argument("--action-mode", choices=("delta", "abs"), default="delta")
    ap.add_argument("--chunk-len", type=int, default=8)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--obs-noise", type=float, default=0.003)
    ap.add_argument("--max-episodes", type=int, default=0, help="Cap number of kept manifest episodes (0 = all).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (capped at 4).")
    args = ap.parse_args(argv)

    cfg = BCTrainConfig(
        obs_mode=args.obs_mode,
        action_mode=args.action_mode,
        chunk_len=args.chunk_len,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        obs_noise_std=args.obs_noise,
        max_episodes=args.max_episodes,
        seed=args.seed,
        threads=args.threads,
    )
    out_dir = REPO_ROOT / "outputs" / "checkpoints" / args.name
    summary = train_bc(
        cfg,
        manifest_path=args.manifest,
        episodes_root=args.episodes,
        out_dir=out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
