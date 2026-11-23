"""Statistics of the image design that sees both calibration controls (S_2; Supplementary Section S4, table both-controls).

    python analysis/both_controls_stats.py <results root> <out.json>

Pooled change of one design relative to another over the three uniform-budget rates, with an identity- or scene-level
bootstrap interval (crc.stats), for response error and captured-view image error. HRAvatar and relightable scenes read
the S_2 results written by experiments/both_controls_image.py (folder both_controls_20261123); on GaussianAvatars, S
already averages image error over the source and the changed calibration frames, so S_2 = S there.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import stats  # noqa: E402
from crc.protocol import HRAVATAR, GAUSSIANAVATARS, R3DG  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
rd = lambda p: json.loads(Path(p).read_text())
H2, H3 = root / 'allocation_headroom_h2_20261118', root / 'rate_tiers_h3_20261118'
H4B, BC = root / 'r3dg_allocation_h4b_20261119', root / 'both_controls_20261123'
mae = lambda m: m['mae'] if isinstance(m, dict) else m


def resolve(path):
    """Result files store each distinct schedule once; designs with identical schedules point to it through an alias map."""
    j = rd(path)
    if 'res' in j:
        return {n: j['res'][j['alias'][n]] for n in j['alias']}
    al = j.get('_alias', {k: k for k in j if not k.startswith('_')})
    return {n: j[al[n]] for n in al}


def pooled(units, rates, get, a, b):
    """Mean over units of the per-unit mean (over rates) of a/b - 1, with its bootstrap interval."""
    per = [float(np.mean([get(u, r, a) / get(u, r, b) for r in rates])) - 1 for u in units]
    return dict(mean=float(np.mean(per)), ci=[float(c) for c in stats.bootstrap_ci(per)], units_better=int(sum(p < 0 for p in per)), n=len(per))


res = {}
# ---------------------------------------------------------------- HRAvatar: 144 / 176 / 208 bits, relighting response
units, rates, m = HRAVATAR['evaluation'], ['t144', 't176', 't208'], {}
for u in units:
    m[(u, 't176')] = {n: e['metrics'] for n, e in resolve(H2 / 'hravatar/eval' / u / 'judge/results.json').items()}
    for t in ('t144', 't208'):
        m[(u, t)] = {n: e['metrics'] for n, e in resolve(H3 / 'hravatar' / u / t / 'results.json').items()}
    s2 = rd(BC / 'hravatar' / u / 'summary.json')
    for t in rates:
        for v in ('id', 'sh'):
            m[(u, t)][f'S2_{v}'] = s2[f'{t}_B_{v}']['metrics']
resp = lambda u, r, d: mae(m[(u, r)][d]['mv_relight_delta'])
img = lambda u, r, d: mae(m[(u, r)][d]['mv_captured'])
res['HRAvatar'] = {
    'response': {f'{a}/{b}': pooled(units, rates, resp, a, b) for a, b in
                 [('S2_sh', 'S_sh'), ('R_sh', 'S2_sh'), ('S2_id', 'S_id'), ('R_id', 'S2_id'), ('S_sh', 'S_id'), ('S2_sh', 'S2_id'), ('R_sh', 'R_id')]},
    'captured_image': {f'{a}/{b}': pooled(units, rates, img, a, b) for a, b in [('R_sh', 'S2_sh'), ('S2_sh', 'S_sh')]}}

# ---------------------------------------------------------------- GaussianAvatars: 472 / 590 / 708 bits, S_2 = S
units, rates, m = GAUSSIANAVATARS['evaluation'], ['b8', 'b10', 'b12'], {}
for u in units:
    m[(u, 'b8')] = resolve(H3 / 'ga' / u / 'b8/results.json')
    Rj, Dj = rd(H2 / 'ga/eval' / u / 'judge/results.json'), rd(H2 / 'ga/eval' / u / 'design.json')['designs']
    for t in ('b10', 'b12'):
        m[(u, t)] = {}
        for n in ('S_sh', 'R_sh'):
            k = f'{t}_{n}'
            if k not in Rj:   # duplicates were stored once; resolve by identical schedule
                k = [q for q, v in Rj.items() if 'same_as' not in v and v['schedule'] == Dj[k]][0]
            e = Rj[k]; m[(u, t)][n] = Rj[e['same_as']] if 'same_as' in e else e
resp = lambda u, r, d: m[(u, r)][d]['mv_expression_delta']
img = lambda u, r, d: m[(u, r)][d]['mv_image']
res['GaussianAvatars'] = {'response': {'R_sh/S2_sh': pooled(units, rates, resp, 'R_sh', 'S_sh')},
                          'captured_image': {'R_sh/S2_sh': pooled(units, rates, img, 'R_sh', 'S_sh')}}

# ---------------------------------------------------------------- relightable scenes: 528 / 660 / 792 bits
units, rates, m = list(R3DG['scenes']), ['b8', 'b10', 'b12'], {}
for u in units:
    j, s2 = rd(H4B / 'eval' / u / 'results.json'), rd(BC / 'r3dg' / 'summary' / u / 'summary.json')
    for t in rates:
        m[(u, t)] = {n: e['metrics'] for n, e in j[t].items()}
        for v in ('id', 'sh'):
            m[(u, t)][f'S2_{v}'] = s2[f'{t}_B_{v}']['metrics']
resp = lambda u, r, d: m[(u, r)][d]['relight_delta']
img = lambda u, r, d: m[(u, r)][d]['image_original']
res['R3DG'] = {
    'response': {f'{a}/{b}': pooled(units, rates, resp, a, b) for a, b in
                 [('S2_sh', 'S_sh'), ('R_sh', 'S2_sh'), ('R_sh', 'S_sh'), ('S2_id', 'S_id'), ('R_id', 'S2_id')]},
    'captured_image': {f'{a}/{b}': pooled(units, rates, img, a, b) for a, b in [('R_sh', 'S2_sh'), ('S2_sh', 'S_sh')]},
    'per_rate_R_sh/S_sh': {r: float(np.mean([resp(u, r, 'R_sh') / resp(u, r, 'S_sh') for u in units]) - 1) for r in rates}}

out.write_text(json.dumps(res, indent=1))
for a, d in res.items():
    for kind in ('response', 'captured_image'):
        for k, x in d[kind].items():
            print(f"{a:16s} {kind:15s} {k:12s} {100 * x['mean']:+6.1f}% [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]  better {x['units_better']}/{x['n']}")
