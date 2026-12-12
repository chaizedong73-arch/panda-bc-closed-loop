"""Deterministic multi-layer trajectory dedup (ported from Project D `rde.dedup`).

Invariant:
  - Always processes episodes in ascending `episode_id` order.
  - Union-Find always selects the lexicographically smallest `episode_id` as the
    canonical survivor, guaranteeing identical dedup sets across runs/workers.

Layers:
  1. L1 exact: full `steps_sha256` equality.
  2. L2 trajectory_near: quantized action-delta token 5-gram shingles +
     96x8 banded MinHash LSH (31-bit Mersenne prime, overflow-safe int64) +
     exact Jaccard verification.
"""
from __future__ import annotations

import dataclasses
import hashlib
from collections import defaultdict
from typing import Iterable

import numpy as np

# 31-bit Mersenne prime: (a * x + b) < 2^62 + 2^31 < 2^63 - 1, safe from int64 overflow.
MERSENNE_31 = (1 << 31) - 1


@dataclasses.dataclass
class DupInfo:
    dup_of: str
    kind: str  # exact | trajectory_near
    detail: dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class DedupResult:
    kept: list[str]
    removed: dict[str, DupInfo]
    stats: dict[str, object]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra

    def clusters(self, ids: Iterable[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for i in ids:
            out[self.find(i)].append(i)
        return {k: sorted(v) for k, v in sorted(out.items())}


class MinHasher:
    """Deterministic universal-hash MinHash over 31-bit Mersenne prime."""

    def __init__(self, num_perm: int = 96, seed: int = 20261212) -> None:
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, MERSENNE_31, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, MERSENNE_31, size=num_perm, dtype=np.int64)

    def signature(self, hashes: set[int]) -> np.ndarray:
        if not hashes:
            return np.full(self.num_perm, MERSENNE_31, dtype=np.int64)
        h = np.fromiter((x % MERSENNE_31 for x in hashes), dtype=np.int64, count=len(hashes))
        vals = (self.a[:, None] * h[None, :] + self.b[:, None]) % MERSENNE_31
        return vals.min(axis=1)


def action_shingle_hashes(action_seq: np.ndarray, *, quant_bins: int = 32, shingle_len: int = 5) -> set[int]:
    """Quantize action trajectory into discrete tokens and hash k-gram shingles."""
    if action_seq.shape[0] < 2:
        return set()
    # Joint targets live in [-pi, pi], gripper in [0, 1]
    lo = np.array([-3.2, -3.2, -3.2, -3.2, -3.2, -0.5, -3.2, 0.0], dtype=float)
    hi = np.array([3.2, 3.2, 3.2, 0.5, 3.2, 4.0, 3.2, 1.0], dtype=float)
    norm = np.clip((action_seq - lo) / (hi - lo), 0.0, 0.999999)
    q = (norm * quant_bins).astype(np.int32)
    tokens = [",".join(str(int(v)) for v in row) for row in q]
    k = min(shingle_len, len(tokens))
    grams = {"|".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _banded_pairs(signatures: dict[str, np.ndarray], bands: int) -> set[tuple[str, str]]:
    per_band = max(1, len(next(iter(signatures.values()))) // bands)
    pairs: set[tuple[str, str]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[str]] = defaultdict(list)
        lo, hi = band * per_band, (band + 1) * per_band
        for sid, sig in signatures.items():
            buckets[sig[lo:hi].tobytes()].append(sid)
        for members in buckets.values():
            if len(members) < 2:
                continue
            members.sort()
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    return pairs


def dedup_episodes(
    records: Iterable[dict],
    *,
    exact: bool = True,
    traj_jaccard: float = 0.90,
    shingle_len: int = 5,
    quant_bins: int = 32,
    num_perm: int = 96,
    bands: int = 8,
    seed: int = 20261212,
) -> DedupResult:
    recs = sorted(records, key=lambda r: r["episode_id"])
    ids = [r["episode_id"] for r in recs]
    by_id = {r["episode_id"]: r for r in recs}
    removed: dict[str, DupInfo] = {}
    stage_counts = {"exact": 0, "trajectory_near": 0}

    alive = list(ids)
    # ---- L1 exact sha256 ------------------------------------------------
    if exact:
        groups: dict[str, list[str]] = defaultdict(list)
        for r in recs:
            sha = r.get("steps_sha256")
            if sha:
                groups[sha].append(r["episode_id"])
        for g in groups.values():
            if len(g) < 2:
                continue
            g = sorted(g)
            for dup in g[1:]:
                removed[dup] = DupInfo(dup_of=g[0], kind="exact", detail={"sha256_equal": 1.0})
                stage_counts["exact"] += 1
        alive = [i for i in alive if i not in removed]

    # ---- L2 quantized action-trajectory MinHash LSH ---------------------
    cand_pairs_count = 0
    if traj_jaccard is not None and len(alive) > 1:
        mh = MinHasher(num_perm=num_perm, seed=seed)
        shingles = {
            i: action_shingle_hashes(by_id[i]["action_array"], quant_bins=quant_bins, shingle_len=shingle_len)
            for i in alive
        }
        sigs = {i: mh.signature(shingles[i]) for i in alive}
        cand_pairs = _banded_pairs(sigs, bands)
        cand_pairs_count = len(cand_pairs)
        uf = UnionFind()
        for a, b in sorted(cand_pairs):
            j = jaccard(shingles[a], shingles[b])
            if j >= traj_jaccard:
                uf.union(a, b)
        for _, members in uf.clusters(alive).items():
            if len(members) < 2:
                continue
            canon = members[0]
            for dup in members[1:]:
                removed[dup] = DupInfo(
                    dup_of=canon,
                    kind="trajectory_near",
                    detail={"jaccard": round(jaccard(shingles[canon], shingles[dup]), 4)},
                )
                stage_counts["trajectory_near"] += 1
        alive = [i for i in alive if i not in removed]

    stats = {
        "input": len(ids),
        "removed_total": len(removed),
        "by_kind": stage_counts,
        "candidate_pairs_traj": cand_pairs_count,
        "kept": len(alive),
    }
    return DedupResult(kept=alive, removed=removed, stats=stats)
