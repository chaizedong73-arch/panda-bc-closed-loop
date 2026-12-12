"""Milestone 1a — scripted low-dim state demonstration collection (<= 4 cores).

Usage:
    python scripts/02_collect.py --n 80 --seed 1000 --workers 4 --clean
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_loop.collect import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
