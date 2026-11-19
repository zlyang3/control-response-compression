"""Control-response (and source-view image) sensitivity calibration.

For each attribute group g we add a Rademacher perturbation, normalized over the group's entries, whose
norm equals the group's quantization error at a reference uniform bit depth. Three seeds and both signs
give six perturbations. The sensitivity is the mean over the six runs of the rendered distortion divided
by the realized perturbation norm:

    s_g = mean_runs  D(render(theta + delta_g)) / ||delta_g||.

D is the mean absolute error of the render under the source control (image sensitivity, S) or of the
change of the render between two controls (response sensitivity, R). The renderer is supplied by the
asset adapter as a callback, so this module is asset-agnostic.
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .domains import Domain


def rademacher_direction(shape, seed: int, group_index: int) -> np.ndarray:
    """Unit-norm +-1 direction; the seed offset (100 per group) reproduces the published calibrations."""
    rng = np.random.default_rng(seed + 100 * group_index)
    size = int(np.prod(shape))
    return rng.choice([-1.0, 1.0], shape) / np.sqrt(size)


def perturbations(domain: Domain, group: str, group_index: int, values: np.ndarray, amplitude: float,
                  seeds: Sequence[int], signs: Sequence[int] = (1, -1)):
    """Yield (seed, sign, perturbed stored values, realized perturbation norm) for one group."""
    base = domain.pdom(group, values)
    for seed in seeds:
        d = rademacher_direction(base.shape, seed, group_index)
        for sign in signs:
            stored = domain.pinv(group, base + sign * amplitude * d)
            realized = float(np.linalg.norm(domain.pdom(group, stored) - base))
            yield seed, sign, stored, realized


def _value(m):
    return m['mae'] if isinstance(m, Mapping) else float(m)


def calibrate(groups: Sequence[str], teacher: Mapping[str, np.ndarray], domain: Domain,
              reference_error: Mapping[str, float], seeds: Sequence[int],
              render_metrics: Callable[[str, np.ndarray], Mapping], signals: Mapping[str, str],
              log: Callable[[str], None] = print) -> dict:
    """Run the six-perturbation calibration for every group.

    render_metrics(group, perturbed_values) renders the asset with one group replaced and returns a dict of
    distortion metrics; `signals` maps a signal name (e.g. 'S', 'R') to the metric key it uses.
    """
    out = {'groups': {}}
    for gi, g in enumerate(groups):
        runs = []
        for seed, sign, vals, realized in perturbations(domain, g, gi, teacher[g], reference_error[g], seeds):
            m = render_metrics(g, vals)
            runs.append(dict(seed=seed, sign=sign, h=reference_error[g], realized=realized, metrics=m))
        out['groups'][g] = dict(reference_scale=reference_error[g], runs=runs, s=sensitivities_from_runs(runs, signals))
        log(f'calibrated {g}: ' + ', '.join(f'{k}={v:.4g}' for k, v in out['groups'][g]['s'].items()))
    return out


def sensitivities_from_runs(runs: Iterable[Mapping], signals: Mapping[str, str]) -> dict:
    runs = list(runs)
    return {q: float(np.mean([_value(r['metrics'][k]) / r['realized'] for r in runs])) for q, k in signals.items()}


def own(results: Mapping, groups: Sequence[str], signals: Iterable[str]) -> dict:
    """{signal: {group: s_g}} for one asset from its calibration results."""
    return {q: {g: results['groups'][g]['s'][q] for g in groups} for q in signals}


def shared(results_by_unit: Mapping[str, Mapping], units: Sequence[str], groups: Sequence[str], signals: Iterable[str]) -> dict:
    """Mean sensitivity over `units` (development identities, or the other scenes for leave-one-scene-out)."""
    return {q: {g: float(np.mean([results_by_unit[u]['groups'][g]['s'][q] for u in units])) for g in groups} for q in signals}
