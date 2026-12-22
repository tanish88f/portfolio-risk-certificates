"""Run-aware indexing shared by dependence and spectral procedures."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
from numpy.typing import NDArray


def contiguous_segment_groups(
    segment_ids: Sequence[Hashable] | None,
    n_samples: int,
) -> tuple[NDArray[np.int64], ...]:
    """Return contiguous index groups and reject reused episode identifiers.

    A segment id denotes one episode, not merely a state label.  Reusing the
    same id after another segment would make equality-based lag logic bridge a
    run boundary, so it is rejected explicitly.
    """

    n = int(n_samples)
    if n < 0:
        raise ValueError("n_samples cannot be negative")
    if segment_ids is None:
        return () if n == 0 else (np.arange(n, dtype=np.int64),)
    labels = list(segment_ids)
    if len(labels) != n:
        raise ValueError("segment_ids must contain one id per sample")
    if n == 0:
        return ()

    groups: list[NDArray[np.int64]] = []
    seen: set[Hashable] = set()
    start = 0
    current = labels[0]
    try:
        if current != current:
            raise ValueError("segment ids cannot be NaN-like")
        hash(current)
    except TypeError as exc:
        raise ValueError("segment ids must be hashable scalars") from exc

    for index in range(1, n + 1):
        at_boundary = index == n or labels[index] != current
        if not at_boundary:
            continue
        if current in seen:
            raise ValueError("each segment id must occur in exactly one contiguous block")
        seen.add(current)
        groups.append(np.arange(start, index, dtype=np.int64))
        if index < n:
            start = index
            current = labels[index]
            try:
                if current != current:
                    raise ValueError("segment ids cannot be NaN-like")
                hash(current)
            except TypeError as exc:
                raise ValueError("segment ids must be hashable scalars") from exc
    return tuple(groups)


def segmented_circular_block_indices(
    groups: tuple[NDArray[np.int64], ...],
    n_samples: int,
    block_length: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Resample blocks without crossing or repeatedly wrapping short runs."""

    n = int(n_samples)
    block = int(block_length)
    if n < 1 or not groups:
        raise ValueError("at least one sample group is required")
    if block < 1:
        raise ValueError("block_length must be positive")
    lengths = np.asarray([len(group) for group in groups], dtype=float)
    sampled: list[int] = []
    while len(sampled) < n:
        remaining = n - len(sampled)
        takes = np.minimum(np.minimum(block, lengths), remaining)
        # A uniformly chosen circular sub-block of length ``take_g`` contains
        # any particular row of group g with probability take_g / L_g.  Thus
        # choosing group g with probability proportional to L_g / take_g makes
        # every source row have the same marginal resampling probability at
        # every draw, even when runs are shorter than the global block length.
        # Weighting groups merely by L_g would under-sample short episodes.
        weights = lengths / takes
        probabilities = weights / np.sum(weights)
        group_index = int(rng.choice(len(groups), p=probabilities))
        group = groups[group_index]
        # A block may wrap once inside a run, but cannot repeat a short run many
        # times merely because a global block length exceeds that run's length.
        take = int(takes[group_index])
        start = int(rng.integers(0, len(group)))
        sampled.extend(int(group[(start + offset) % len(group)]) for offset in range(take))
    return np.asarray(sampled, dtype=np.int64)


def lagged_group_pairs(
    groups: tuple[NDArray[np.int64], ...],
    lag: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return all within-episode index pairs at a common positive lag."""

    ell = int(lag)
    if ell < 1:
        raise ValueError("lag must be positive")
    left = [group[:-ell] for group in groups if len(group) > ell]
    right = [group[ell:] for group in groups if len(group) > ell]
    if not left:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(left), np.concatenate(right)
