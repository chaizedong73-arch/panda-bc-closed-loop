"""Low-dim state dataset writer: one directory per episode, append-only, diff-friendly."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def _round(x, nd: int = 6):
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    if isinstance(x, np.ndarray):
        return [_round(v, nd) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


@dataclasses.dataclass
class EpisodeWriter:
    root: Path
    episode_id: str
    meta: dict
    t0_unix: float = dataclasses.field(default_factory=time.time)
    t0_wall: float = dataclasses.field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        self.dir = Path(self.root) / self.episode_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps_path = self.dir / "steps.jsonl"
        self._fh = self.steps_path.open("w", encoding="utf-8")
        self.n = 0
        self._t_sim0: float | None = None

    def add_step(self, rec) -> None:
        if self._t_sim0 is None:
            self._t_sim0 = float(rec.t_sim)
        row = {
            "i": self.n,
            "t_sim": _round(rec.t_sim),
            "t_rel_sim": _round(float(rec.t_sim) - self._t_sim0),
            "t_wall": _round(rec.t_wall),
            "t_unix": _round(self.t0_unix + float(rec.t_wall), 6),
            "qpos": _round(rec.qpos),
            "qvel": _round(rec.qvel),
            "ctrl": _round(rec.ctrl),
            "action": _round(rec.action),
            "ee_pos": _round(rec.ee_pos),
            "ee_quat_wxyz": _round(rec.ee_quat),
            "grasp_point": _round(rec.grasp_point),
            "cube_pos": _round(rec.cube_pos),
            "cube_quat_wxyz": _round(rec.cube_quat),
            "gripper": _round(rec.gripper),
            "phase": rec.phase,
        }
        self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.n += 1

    def close(self, outcome: dict) -> str:
        self._fh.close()
        self.meta.update(outcome)
        self.meta["t0_unix"] = round(self.t0_unix, 6)
        self.meta["n_steps"] = self.n
        self.meta["recorded_wall_s"] = round(time.perf_counter() - self.t0_wall, 4)
        self.meta["files"] = {
            "steps_sha256": hashlib.sha256(self.steps_path.read_bytes()).hexdigest(),
        }
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8"
        )
        return self.meta["files"]["steps_sha256"]

    def abort(self, outcome: dict) -> None:
        """Keep failed attempts as evidence, marked clearly."""
        self._fh.close()
        self.meta.update(outcome)
        self.meta["t0_unix"] = round(self.t0_unix, 6)
        self.meta["n_steps"] = self.n
        self.meta["status"] = "aborted"
        self.meta["files"] = {
            "steps_sha256": hashlib.sha256(self.steps_path.read_bytes()).hexdigest(),
        }
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8"
        )
