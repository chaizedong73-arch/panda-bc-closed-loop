"""Filesystem + asset location helpers.

The MuJoCo Menagerie checkout is deliberately kept *outside* the repo (it is a
~44 MB asset tree) and pinned to one commit in ``configs/menagerie_commit.txt``.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
QC_DIR = DATA_DIR / "qc"

MENAGERIE_ROOT = Path(
    os.environ.get("MENAGERIE", Path.home() / "third_party" / "mujoco_menagerie")
)
PANDA_DIR = MENAGERIE_ROOT / "franka_emika_panda"
PANDA_XML = PANDA_DIR / "panda.xml"


def serialized_path(path: str | Path) -> str:
    """Return a portable artifact path without exposing external directories."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def require_panda() -> Path:
    if not PANDA_XML.is_file():
        raise SystemExit(
            f"Panda model not found at {PANDA_XML}.\n"
            "Run scripts/setup_env.sh first (it clones mujoco_menagerie at the pinned commit)."
        )
    return PANDA_XML
