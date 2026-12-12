"""Content-addressed versioned manifest (compatible with Project D `rde.manifest/1`).

Directly reuses the schema and deterministic-core design handed off from
`robot-data-eval` (`HANDOFF_TO_A.md`):
  - Version: `v1-<dataset_name>-<config_sha256[:10]>-<kept_ids_sha256[:10]>`
  - Deterministic `core` hashed into `content_digest`
  - Non-deterministic metadata (`runtime`, `environment`, `timing`, `created_at`)
    strictly excluded from `content_digest` so config-driven reruns across
    different worker counts yield byte-identical `content_digest`.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .paths import REPO_ROOT


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def digest_lines(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()
        return head or "n/a"
    except Exception:  # noqa: BLE001
        return "n/a"


def environment() -> dict[str, Any]:
    import mujoco
    import numpy

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "mujoco": mujoco.__version__,
    }


def build_manifest(
    *,
    dataset: dict[str, Any],
    config: dict[str, Any],
    counts: dict[str, int],
    kept_ids: list[str],
    rejected: dict[str, list[str]],
    records: dict[str, dict[str, Any]],
    source_locks: dict[str, Any],
    timing: dict[str, Any],
    runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sorted_kept = sorted(kept_ids)
    rejected_lines = [
        f"{sid}\t{','.join(sorted(reasons))}"
        for sid, reasons in sorted(rejected.items())
    ]
    kept_digest = digest_lines(sorted_kept)
    rej_digest = digest_lines(rejected_lines)
    kept_sig = [
        [
            sid,
            records[sid].get("steps_sha256"),
            records[sid].get("seed"),
            records[sid].get("n_steps"),
        ]
        for sid in sorted_kept
    ]
    version = f"v1-{dataset['name']}-{config['sha256'][:10]}-{kept_digest[:10]}"

    core = {
        "schema": "rde.manifest/1",
        "version": version,
        "dataset": dataset,
        "config": config,
        "counts": counts,
        "digests": {
            "kept_ids": kept_digest,
            "rejected_ids": rej_digest,
            "kept_content": digest(kept_sig),
        },
        "kept_episodes": [
            {
                "episode_id": sid,
                "seed": records[sid].get("seed"),
                "n_steps": records[sid].get("n_steps"),
                "steps_sha256": records[sid].get("steps_sha256"),
            }
            for sid in sorted_kept
        ],
        "sources": source_locks,
    }
    return {
        **core,
        "content_digest": digest(core),
        "runtime": runtime or {},
        "environment": environment(),
        "timing": timing,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_manifest(
    manifest: dict[str, Any],
    rejected: dict[str, list[str]],
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    version = manifest["version"]
    path = out_dir / f"{version}.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write rejected.jsonl inside versioned subfolder (Project D convention)
    sub = out_dir / version
    sub.mkdir(parents=True, exist_ok=True)
    rej_path = sub / "rejected.jsonl"
    rej_lines = [
        json.dumps({"sample_id": sid, "reasons": sorted(reasons)}, ensure_ascii=False)
        for sid, reasons in sorted(rejected.items())
    ]
    rej_path.write_text(("\n".join(rej_lines) + "\n") if rej_lines else "", encoding="utf-8")

    try:
        rel_path = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_path = path.as_posix()
    latest = out_dir / "latest.json"
    latest.write_text(
        json.dumps(
            {
                "version": version,
                "content_digest": manifest["content_digest"],
                "path": rel_path,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return path


def load_latest_manifest(manifests_dir: Path | None = None) -> dict[str, Any]:
    mdir = manifests_dir or (REPO_ROOT / "manifests")
    latest_path = mdir / "latest.json"
    if not latest_path.is_file():
        raise FileNotFoundError(f"missing {latest_path}; run scripts/03_data_pipeline.py first")
    pointer = json.loads(latest_path.read_text(encoding="utf-8"))
    target = Path(pointer["path"])
    if not target.is_absolute():
        target = REPO_ROOT / target
    return json.loads(target.read_text(encoding="utf-8"))
