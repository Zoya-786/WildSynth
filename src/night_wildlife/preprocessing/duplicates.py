"""Exact content-hash duplicate detection and optional bucketed perceptual hashing."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def compute_file_hash(path: Path, algorithm: str = "sha256", chunk_bytes: int = 65536) -> str:
    """Compute cryptographic hash of file contents incrementally."""
    hasher = hashlib.new(algorithm)
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def compute_dhash(image_path: Path, hash_size: int = 8) -> str | None:
    """Compute a 64-bit difference hash (dHash) on a small grayscale resize."""
    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        diff = resized[:, 1:] > resized[:, :-1]
        bits = "".join("1" if v else "0" for v in diff.flatten())
        return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"
    except Exception:
        return None


def assign_duplicate_groups(
    df: pd.DataFrame,
    enable_near_duplicate: bool = False,
    hamming_threshold: int = 4,
) -> pd.DataFrame:
    """Assign deterministic exact `duplicate_group` IDs (and optional `near_duplicate_group`).

    Exact duplicates share identical `content_hash`. Unique files receive empty string `""`.
    Near-duplicates use prefix bucketing to avoid naive O(N^2) all-pairs comparison.
    """
    out = df.copy()
    if "content_hash" in out.columns:
        valid_hashes = out["content_hash"].fillna("").astype(str)
        counts = valid_hashes[valid_hashes != ""].value_counts()
        dup_hashes = sorted(counts[counts > 1].index.tolist())
        hash_to_group = {h: f"dup_{idx:06d}" for idx, h in enumerate(dup_hashes, start=1)}
        out["duplicate_group"] = valid_hashes.map(lambda h: hash_to_group.get(h, ""))
    else:
        out["duplicate_group"] = ""

    if enable_near_duplicate and "perceptual_hash" in out.columns:
        out["near_duplicate_group"] = _bucketed_near_duplicates(
            out["perceptual_hash"].fillna("").astype(str).tolist(),
            hamming_threshold=hamming_threshold,
        )
    else:
        out["near_duplicate_group"] = ""

    return out


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _bucketed_near_duplicates(phashes: list[str], hamming_threshold: int = 4) -> list[str]:
    """Group perceptual hashes using 4-chunk pigeonhole bucketing (fast sub-quadratic)."""
    n = len(phashes)
    groups = [""] * n
    buckets: dict[tuple[int, str], list[int]] = defaultdict(list)

    for idx, ph in enumerate(phashes):
        if len(ph) != 16:
            continue
        for part in range(4):
            buckets[(part, ph[part * 4 : (part + 1) * 4])].append(idx)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for i in range(len(indices)):
            idx_a = indices[i]
            ph_a = phashes[idx_a]
            for j in range(i + 1, len(indices)):
                idx_b = indices[j]
                if _hamming_hex(ph_a, phashes[idx_b]) <= hamming_threshold:
                    union(idx_a, idx_b)

    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx, ph in enumerate(phashes):
        if len(ph) == 16:
            comp_members[find(idx)].append(idx)

    group_counter = 1
    for members in comp_members.values():
        if len(members) > 1:
            gid = f"ndup_{group_counter:06d}"
            group_counter += 1
            for m in members:
                groups[m] = gid

    return groups
