"""Build v2 balanced 50% ID + 50% DR-mix dataset and Project D rde.manifest/1.

Merges 80 ID episodes (`data/raw/episodes`) + 80 DR-mix episodes (`data/raw/episodes_dr_v2`),
runs `scripts/03_data_pipeline.py --verify` to enforce hard QC, deterministic dedup, and
cross-concurrency `content_digest` identity (`workers=4` vs `1`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vla_loop.paths import RAW_DIR  # noqa: E402


def _copy_ep(src: Path, dst: Path, new_id: str) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    mp = dst / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["episode_id"] = new_id
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    id_root = RAW_DIR / "episodes"
    dr_root = RAW_DIR / "episodes_dr_v2"
    out_root = RAW_DIR / "episodes_v2_balanced"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    id_eps = sorted(p for p in id_root.iterdir() if p.is_dir() and p.name.startswith("ep_"))
    dr_eps = sorted(p for p in dr_root.iterdir() if p.is_dir() and p.name.startswith("ep_"))

    idx = 0
    for src in id_eps:
        idx += 1
        _copy_ep(src, out_root / f"ep_{idx:04d}", f"ep_{idx:04d}")
    for src in dr_eps:
        idx += 1
        _copy_ep(src, out_root / f"ep_{idx:04d}", f"ep_{idx:04d}")

    cfg_path = REPO_ROOT / "configs" / "data_pipeline_v2_balanced.json"
    rdir = REPO_ROOT / "outputs" / "qc_v2_balanced"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "03_data_pipeline.py"),
            "--episodes", str(out_root),
            "--config", str(cfg_path),
            "--report-dir", str(rdir),
            "--workers", str(args.workers),
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
