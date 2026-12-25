"""Intervals that allow for replies to the same task being related.

Each test task gets several replies, and replies to one task are more alike than replies to
different tasks. So intervals resample whole tasks, not single replies.
"""

from __future__ import annotations

import random
from collections.abc import Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def cluster_interval(
    groups: Sequence[Sequence[float]], draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean over all values, with a 95% percentile bootstrap that resamples groups."""
    groups = [g for g in groups if g]
    if not groups:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        picked = [groups[rng.randrange(len(groups))] for _ in groups]
        estimates.append(mean([v for g in picked for v in g]))
    estimates.sort()
    point = mean([v for g in groups for v in g])
    return point, estimates[int(0.025 * draws)], estimates[int(0.975 * draws) - 1]


def paired_difference(
    pairs: Sequence[tuple[float, float]], draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of b - a over paired tasks, with a 95% bootstrap over tasks."""
    if not pairs:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    diffs = [b - a for a, b in pairs]
    estimates = sorted(
        mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(draws)
    )
    return mean(diffs), estimates[int(0.025 * draws)], estimates[int(0.975 * draws) - 1]
