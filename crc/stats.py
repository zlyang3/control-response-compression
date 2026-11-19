"""Statistics used in the paper.

Designs are compared through per-unit ratios of response error, where a unit is an identity or scene at one
rate. Means are pooled over rates by first averaging each identity's (or scene's) per-rate values; 95%
intervals come from a bootstrap that resamples identities or scenes (20,000 resamples, seed 1711).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable, Mapping, Tuple

import numpy as np

SEED = 1711
RESAMPLES = 20000


def bootstrap_ci(x, resamples: int = RESAMPLES, seed: int = SEED) -> list:
    """Percentile 95% interval of the mean. Same generator calls as the analysis that produced the paper."""
    x = np.asarray(x, np.float64)
    rng = np.random.default_rng(seed)
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(resamples)])
    return np.percentile(b, [2.5, 97.5]).tolist()


def unit_means(records: Mapping[Tuple[str, str, str], Mapping[str, float]], asset: str,
               f: Callable[[Mapping[str, float]], float]) -> np.ndarray:
    """records[(asset, unit, rate)] = {design: response error}. Returns f averaged over rates within each unit."""
    g = defaultdict(list)
    for (a, unit, _), e in records.items():
        if a == asset:
            try:
                g[unit].append(f(e))
            except KeyError:
                continue
    return np.array([np.mean(v) for v in g.values()])


def pooled_change(records, asset: str, design: str, baseline: str = 'U') -> dict:
    """Mean change of `design` relative to `baseline` (negative = lower error), identity-level CI."""
    um = unit_means(records, asset, lambda e: e[design] / e[baseline] - 1)
    return dict(mean=float(um.mean()), ci=bootstrap_ci(um), n_units=int(len(um)), units_worse=int((um > 0).sum()))


def pooled_reduction(records, asset: str, num: str, den: str) -> dict:
    """Mean reduction 1 - num/den (positive = `num` better), identity-level CI."""
    um = unit_means(records, asset, lambda e: 1 - e[num] / e[den])
    return dict(mean_reduction=float(um.mean()), ci_identity_level=bootstrap_ci(um), n_units=int(len(um)),
                units_better=int((um > 1e-12).sum()))


def read_records(rows: Iterable[Mapping[str, str]]):
    """Rows with keys asset, unit, rate, design, resp (the per-unit CSV written by experiments/collect_results.py)."""
    v = defaultdict(dict)
    for r in rows:
        v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
    return v
