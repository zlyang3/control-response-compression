"""Exact integer allocation under an equality constraint (bits per Gaussian).

Use delivery.py instead for measured byte limits. The order of groups and
depths matters when costs tie: only strictly better states replace a state.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

BITS: tuple[int, ...] = tuple(range(6, 17))

Schedule = Dict[str, int]
CostTable = Mapping[str, Mapping[int, float]]


def allocate(cost: CostTable, channels: Mapping[str, int], budget: int,
             groups: Sequence[str] | None = None, bits: Iterable[int] = BITS) -> Schedule:
    """Return the schedule {group: bits} minimising the summed cost at exactly `budget` bits per Gaussian."""
    groups = list(channels) if groups is None else list(groups)
    bits = list(bits)
    best: dict[int, tuple[float, Schedule]] = {0: (0.0, {})}
    for g in groups:
        nxt: dict[int, tuple[float, Schedule]] = {}
        for used, (c0, alloc) in best.items():
            for b in bits:
                u = used + channels[g] * b
                if u > budget:
                    continue
                c = c0 + cost[g][b]
                if u not in nxt or c < nxt[u][0]:
                    nxt[u] = (c, {**alloc, g: b})
        best = nxt
    if budget not in best:
        raise ValueError(f'budget {budget} is not reachable exactly with bit depths {bits[0]}..{bits[-1]}')
    return best[budget][1]


def storage(schedule: Mapping[str, int], channels: Mapping[str, int]) -> int:
    """Bits per Gaussian used by a schedule."""
    return sum(channels[g] * schedule[g] for g in channels)


def uniform(groups: Iterable[str], b: int) -> Schedule:
    return {g: b for g in groups}


def weighted_cost(sensitivity: Mapping[str, float], table: Mapping[int, Mapping], groups: Iterable[str],
                  bits: Iterable[int] = BITS) -> dict:
    """Predicted rendered distortion s_g * e_g(b) from sensitivities and the quantization-error table."""
    return {g: {b: sensitivity[g] * table[b]['e'][g] for b in bits} for g in groups}


def table_cost(table: Mapping[int, Mapping], key: str, groups: Iterable[str], bits: Iterable[int] = BITS) -> dict:
    """Cost read directly from a per-bit table entry, e.g. key='param' (normalized MSE) for design P."""
    return {g: {b: table[b][key][g] for b in bits} for g in groups}
