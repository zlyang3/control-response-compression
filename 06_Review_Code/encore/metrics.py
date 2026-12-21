"""Image and control-response errors against the uncompressed asset (the teacher).

For a control pair (c0, c1) the response error is the mean absolute value of
    [I(A_hat, c1) - I(A_hat, c0)] - [I(A, c1) - I(A, c0)],
each term using its own reference render. All errors are computed on float renders before display clipping.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def mae(x) -> float:
    return float(np.mean(np.abs(x)))


def response_error(pred_c0, pred_c1, teacher_c0, teacher_c1) -> np.ndarray:
    """Per-pixel response error (signed); take np.abs(...).mean() for the scalar error."""
    return (np.asarray(pred_c1, np.float64) - pred_c0) - (np.asarray(teacher_c1, np.float64) - teacher_c0)


# ---------------------------------------------------------------- HRAvatar render folders
def hravatar_score(teacher: Path, pred: Path, spec: Mapping) -> dict:
    """Errors on one yaw of HRAvatar renders laid out as <dir>/expression_fixed_light/NNN.npy and <dir>/light_<name>/NNN.npy.

    captured        : image error under the captured light, every frame
    expression_delta: response to expression change (frame i relative to the first frame of the control set)
    relight_image   : image error under each new light
    relight_delta   : response to relighting (new light relative to the captured light at the same frame)
    """
    errors = {k: [] for k in ['captured', 'expression_delta', 'relight_image', 'relight_delta']}
    load = lambda p, folder, i: np.load(Path(p) / folder / f'{i:03d}.npy').astype(np.float64)
    anchor = load(pred, 'expression_fixed_light', 0) - load(teacher, 'expression_fixed_light', 0)
    for i in range(len(spec['frames'])):
        e = load(pred, 'expression_fixed_light', i) - load(teacher, 'expression_fixed_light', i)
        errors['captured'].append(e)
        if i:
            errors['expression_delta'].append(e - anchor)
        for light in spec['lights']:
            el = load(pred, 'light_' + light, i) - load(teacher, 'light_' + light, i)
            errors['relight_image'].append(el)
            errors['relight_delta'].append(el - e)
    return {k: {'mae': float(np.mean([np.mean(np.abs(e)) for e in v])), 'mse': float(np.mean([np.mean(e * e) for e in v]))}
            for k, v in errors.items()}


def hravatar_multiview(teacher: Path, pred: Path, spec: Mapping) -> dict:
    """hravatar_score at every camera yaw of the control spec, plus means over yaws (mv_*) and a view-change error."""
    per = {y: hravatar_score(Path(teacher) / f'yaw_{y}', Path(pred) / f'yaw_{y}', spec) for y in spec['yaw_degrees']}
    n = len(spec['frames']); vd = []
    ld = lambda d, yy, i: np.load(Path(d) / f'yaw_{yy}' / 'expression_fixed_light' / f'{i:03d}.npy').astype(np.float64)
    for y in spec['yaw_degrees']:
        if y == 0:
            continue
        for i in range(n):
            vd.append((ld(pred, y, i) - ld(teacher, y, i)) - (ld(pred, 0, i) - ld(teacher, 0, i)))
    out = {'per_yaw': {str(y): v for y, v in per.items()}}
    if vd:
        out['view_delta'] = dict(mae=float(np.mean([np.mean(np.abs(e)) for e in vd])), mse=float(np.mean([np.mean(e * e) for e in vd])))
    for k in ['captured', 'expression_delta', 'relight_image', 'relight_delta']:
        out[f'mv_{k}'] = dict(mae=float(np.mean([per[y][k]['mae'] for y in per])), mse=float(np.mean([per[y][k]['mse'] for y in per])))
    return out


# ---------------------------------------------------------------- GaussianAvatars sequences
def expression_score(pred_by_yaw: Mapping, teacher_by_yaw: Mapping) -> dict:
    """Sequences [anchor, frame_1, ...] per yaw: image error and expression-response error (frames relative to the anchor)."""
    err = {y: np.asarray(pred_by_yaw[y], np.float64) - teacher_by_yaw[y] for y in teacher_by_yaw}
    per = {str(y): dict(image=mae(x), expression_delta=mae(x[1:] - x[:1])) for y, x in err.items()}
    out = dict(per_yaw=per, mv_image=float(np.mean([v['image'] for v in per.values()])),
               mv_expression_delta=float(np.mean([v['expression_delta'] for v in per.values()])))
    others = [err[y] - err[0] for y in err if y != 0]
    if others:
        out['view_delta'] = mae(np.concatenate(others))
    return out


# ---------------------------------------------------------------- relightable scenes
def relighting_score(pred: Mapping[str, np.ndarray], teacher: Mapping[str, np.ndarray], lights: Sequence[str]) -> dict:
    """pred/teacher: {'original': renders under the learned light, <light>: renders under each new light}."""
    e0 = pred['original'].astype(np.float64) - teacher['original']
    el = {k: pred[k].astype(np.float64) - teacher[k] for k in lights}
    return dict(image_original=float(np.abs(e0).mean()), relight_image=float(np.mean([np.abs(el[k]).mean() for k in lights])),
                relight_delta=float(np.mean([np.abs(el[k] - e0).mean() for k in lights])))



def paired_scores(pred, teacher, pairs):
    """Equal image weights (S), equal endpoint incidences (Sw), and change error (R).

    Inputs are aligned float arrays [control, ...]. Each pair is (start, end);
    repeated indices are intentional. The remaining axes have equal weights.
    """
    p, t = np.asarray(pred, np.float64), np.asarray(teacher, np.float64)
    if p.shape != t.shape or p.ndim < 2:
        raise ValueError("Provide matching arrays [control, ...].")
    edges = np.asarray(pairs)
    if (edges.ndim != 2 or 0 in edges.shape or edges.shape[1] != 2
            or edges.dtype.kind not in 'iu' or edges.min() < 0 or edges.max() >= len(t)):
        raise ValueError("Expected nonempty, zero-based (start, end) index pairs.")
    err = p - t
    single = np.abs(err).reshape(len(err), -1).mean(axis=1)
    response = np.mean([mae(err[j] - err[i]) for i, j in edges])
    return dict(S=float(single.mean()), Sw=float(single[edges].mean()), R=float(response))
