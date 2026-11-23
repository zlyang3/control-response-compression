"""Supplementary table of comparisons by rate group (label tab:perrate).

    python tables/rate_groups.py <out dir> <results root> <collect dir>

Each row is the mean reduction 1 - a/b over units (an identity or scene at one rate), with a bootstrap interval over
those units (crc.stats) and the number of units in which a is strictly lower. Response errors come from
analysis/collect.py; LPIPS values are read from the stored evaluations.
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import stats  # noqa: E402
from crc.protocol import HRAVATAR, GAUSSIANAVATARS, R3DG  # noqa: E402

OUTD, R, COLL = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUTD.mkdir(parents=True, exist_ok=True)
H3, H4B = R / 'rate_tiers_h3_20261118', R / 'r3dg_allocation_h4b_20261119'
HR, GA, SC = HRAVATAR['evaluation'], GAUSSIANAVATARS['evaluation'], list(R3DG['scenes'])

v = defaultdict(dict)   # (asset, unit, rate) -> design -> response error; the default-rule rate is 'H'
for r in csv.DictReader(open(COLL / 'units.csv')):
    v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
for r in csv.DictReader(open(COLL / 'heuristic.csv')):
    v[(r['asset'], r['unit'], 'H')][r['design']] = float(r['resp'])
for r in csv.DictReader(open(COLL / 'r3dg.csv')):
    if r['set'] == 'merged':
        v[('R3DG merged', r['unit'], 'H' if r['tier'] == 'bH' else r['tier'])][r['design']] = float(r['resp'])


def alias(path):
    j = json.loads(Path(path).read_text()); return {n: j['res'][j['alias'][n]] for n in j['alias']}


lp = defaultdict(dict)   # LPIPS of relit (HRAvatar, R3DG) or expression (GaussianAvatars) images
for u in HR:
    for t, k in [('t144', '144'), ('t152', 'H'), ('t208', '208')]:
        for n, e in alias(H3 / 'hravatar' / u / t / 'results.json').items():
            lp[('HRAvatar', u, k)][n] = e['lpips']['lpips_relit']
for u in GA:
    for t, k in [('b8', 'b8'), ('bH', 'H')]:
        for n, e in alias(H3 / 'ga' / u / t / 'results.json').items():
            lp[('GaussianAvatars', u, k)][n] = e['lpips']
for u in SC:
    j = json.loads((H4B / 'eval' / u / 'results.json').read_text())
    for t in ('b8', 'b10', 'b12'):
        for n, e in j[t].items():
            lp[('R3DG', u, t)][n] = e['lpips_relit']


def row(src, keys, a, b, interval=True, count=True):
    red = [1 - src[k][a] / src[k][b] for k in keys]
    m = f'${100 * np.mean(red):+.1f}\\%$'
    ci = '[' + ', '.join(f'${100 * x:+.1f}$'.replace('$+0.0$', '$0.0$').replace('$-0.0$', '$0.0$') for x in stats.bootstrap_ci(red)) + ']' if interval else '--'
    return m, ci, (f'{sum(x > 0 for x in red)}/{len(red)}' if count else '--')


sub = lambda d: {'R_id': 'R\\textsubscript{id}', 'S_id': 'S\\textsubscript{id}', 'R_sh': 'R\\textsubscript{sh}', 'S_sh': 'S\\textsubscript{sh}'}[d]
RV = lambda a, b: f'{sub(a)} vs {sub(b)}'
LV = lambda a, b: f'LPIPS, {sub(a)} vs {sub(b)}'
DR = f'{sub("R_sh")} vs default rule'
rows = [
    ('HRAvatar', '176', RV('R_id', 'S_id'), row(v, [('HRAvatar', u, '176') for u in HR], 'R_id', 'S_id')),
    ('HRAvatar', '176', RV('R_sh', 'S_sh'), row(v, [('HRAvatar', u, '176') for u in HR], 'R_sh', 'S_sh')),
    ('HRAvatar', '144, 152, 208', RV('R_sh', 'S_sh'), row(v, [('HRAvatar', u, t) for u in HR for t in ('144', 'H', '208')], 'R_sh', 'S_sh')),
    ('HRAvatar', '152', DR, row(v, [('HRAvatar', u, 'H') for u in HR], 'R_sh', 'H')),
    ('HRAvatar', '144, 152, 208', LV('R_sh', 'S_sh'), row(lp, [('HRAvatar', u, t) for u in HR for t in ('144', 'H', '208')], 'R_sh', 'S_sh')),
    None,
    ('GaussianAvatars', 'b10, b12', RV('R_id', 'S_id'), row(v, [('GaussianAvatars', u, t) for u in GA for t in ('b10', 'b12')], 'R_id', 'S_id')),
    ('GaussianAvatars', 'b10, b12', RV('R_sh', 'S_sh'), row(v, [('GaussianAvatars', u, t) for u in GA for t in ('b10', 'b12')], 'R_sh', 'S_sh')),
    ('GaussianAvatars', 'b8, bH', RV('R_sh', 'S_sh'), row(v, [('GaussianAvatars', u, t) for u in GA for t in ('b8', 'H')], 'R_sh', 'S_sh')),
    ('GaussianAvatars', 'bH', DR, row(v, [('GaussianAvatars', u, 'H') for u in GA], 'R_sh', 'H')),
    ('GaussianAvatars', 'b8, bH', LV('R_sh', 'S_sh'), row(lp, [('GaussianAvatars', u, t) for u in GA for t in ('b8', 'H')], 'R_sh', 'S_sh')),
    None,
    ('R3DG, one group', 'b8, b10, b12', RV('R_sh', 'S_sh'), row(v, [('R3DG merged', u, t) for u in SC for t in ('b8', 'b10', 'b12')], 'R_sh', 'S_sh')),
    ('R3DG, one group', 'bH', DR, row(v, [('R3DG merged', u, 'H') for u in SC], 'R_sh', 'H')),
    ('R3DG, stored tensors', 'b8, b10, b12', RV('R_sh', 'S_sh'), row(v, [('R3DG', u, t) for u in SC for t in ('b8', 'b10', 'b12')], 'R_sh', 'S_sh')),
    ('R3DG, stored tensors', 'bH', DR, row(v, [('R3DG', u, 'H') for u in SC], 'R_sh', 'H')),
    ('R3DG, stored tensors', 'b8, b10, b12', LV('R_sh', 'S_sh'), row(lp, [('R3DG', u, t) for u in SC for t in ('b8', 'b10', 'b12')], 'R_sh', 'S_sh')),
]
lines = [r'\addlinespace[2pt]' if r is None else f'{r[0]} & {r[1]} & {r[2]} & ' + ' & '.join(r[3]) + r'\\' for r in rows]
(OUTD / 'rate-groups-rows.tex').write_text('\n'.join(lines) + '\n'); print('wrote rate-groups-rows.tex')
