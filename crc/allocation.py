"""Exact integer bit allocation at fixed storage.

Every design in the paper solves

    min_b  sum_g cost_g(b_g)   subject to   sum_g d_g * b_g = B,   b_g in {6, ..., 16},

where d_g is the number of channels of attribute group g and B the budget in bits per Gaussian.
The solver is an exact dynamic programme over the integer budget. Groups are visited in the given
order, bit depths in increasing order, and a state is replaced only by a strictly lower cost, so
ties resolve deterministically (this order reproduces the published schedules exactly).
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


def codec_heuristic(groups: Iterable[str], position_group: str = 'xyz', position_bits: int = 16, other_bits: int = 8) -> Schedule:
    """GSCodec Studio default precision: 16 bits for positions, 8 bits for every other attribute."""
    return {g: (position_bits if g == position_group else other_bits) for g in groups}


def weighted_cost(sensitivity: Mapping[str, float], table: Mapping[int, Mapping], groups: Iterable[str],
                  bits: Iterable[int] = BITS) -> dict:
    """Predicted rendered distortion s_g * e_g(b) from sensitivities and the quantization-error table."""
    return {g: {b: sensitivity[g] * table[b]['e'][g] for b in bits} for g in groups}


def table_cost(table: Mapping[int, Mapping], key: str, groups: Iterable[str], bits: Iterable[int] = BITS) -> dict:
    """Cost read directly from a per-bit table entry, e.g. key='param' (normalized MSE) for design P."""
    return {g: {b: table[b][key][g] for b in bits} for g in groups}


def designs_at_budget(table: Mapping[int, Mapping], channels: Mapping[str, int], budget: int,
                      sens_own: Mapping[str, Mapping[str, float]], sens_shared: Mapping[str, Mapping[str, float]],
                      signals: Iterable[str] = ('S', 'R'), l1_table: Mapping[int, Mapping[str, float]] | None = None,
                      reference: tuple[str, Schedule] | None = None, groups: Sequence[str] | None = None) -> dict:
    """All designs compared in the paper at one budget.

    reference : optional (name, schedule) of the baseline at this budget, e.g. ('U', uniform) or ('H', heuristic).
    P         : normalized parameter MSE;  P_L1 : raw L1 attribute error (if l1_table is given);
    {q}_id / {q}_sh : sensitivity-weighted designs with own / shared sensitivities for each signal q.
    """
    groups = list(channels) if groups is None else list(groups)
    out: dict[str, Schedule] = {}
    if reference is not None:
        name, sched = reference
        if storage(sched, channels) != budget:
            raise ValueError(f'reference {name} uses {storage(sched, channels)} bits, not {budget}')
        out[name] = dict(sched)
    out['P'] = allocate(table_cost(table, 'param', groups), channels, budget, groups)
    if l1_table is not None:
        out['P_L1'] = allocate({g: {b: l1_table[b][g] for b in BITS} for g in groups}, channels, budget, groups)
    for q in signals:
        out[f'{q}_id'] = allocate(weighted_cost(sens_own[q], table, groups), channels, budget, groups)
        out[f'{q}_sh'] = allocate(weighted_cost(sens_shared[q], table, groups), channels, budget, groups)
    for n, p in out.items():
        assert storage(p, channels) == budget, n
    return out


def mixed_sensitivity(sens: Mapping[str, Mapping[str, float]], table: Mapping[int, Mapping], groups: Iterable[str],
                      controls: Sequence[str] = ('R', 'Rx'), reference_bits: int = 11) -> tuple[dict, dict]:
    """Equal-weight multi-control sensitivity s^M_g = sum_c s^c_g / D^c with D^c = sum_g s^c_g e_g(reference_bits)."""
    groups = list(groups)
    D = {c: sum(sens[c][g] * table[reference_bits]['e'][g] for g in groups) for c in controls}
    return {g: sum(sens[c][g] / D[c] for c in controls) for g in groups}, D
