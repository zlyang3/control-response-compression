"""How much the image and response signals disagree, from calibration alone (no evaluation renders).

    python analysis/signal_disagreement.py <results root> [<collect dir>]

For each evaluation identity or scene at the middle rate, the predicted extra response distortion of the image-guided
schedule is  sum_g s^R_g e_g(b^S_g) / sum_g s^R_g e_g(b^R_g) - 1,  with shared sensitivities and the asset's own
quantization-error table (Supplementary Section S4). Also counts the units at the uniform-budget rates where the
shared image and response designs choose identical schedules. With the output of analysis/collect.py, it also gives
the measured counterpart in the same form and at the same rate (response error of S_sh relative to R_sh, minus 1).
"""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1]); H = O / 'allocation_headroom_h2_20261118'; H3 = O / 'rate_tiers_h3_20261118'; R4 = O / 'r3dg_allocation_h4b_20261119'
rd = lambda p: json.loads(Path(p).read_text())
J = lambda sens, tab, sched: sum(sens[g] * tab[str(sched[g])]['e'][g] for g in sched)
HR = ['biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng']
GA = ['nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng']
SC = ['hotdog', 'air_baloons', 'chair', 'jugs', 'lego', 'ficus', 'ship', 'drums']
res = {}

v, same, n = [], 0, 0
for s in HR:
    d = rd(H / 'hravatar/eval' / s / 'design.json'); R = d['sens_shared']['R']
    v.append(J(R, d['table'], d['designs']['S_sh']) / J(R, d['table'], d['designs']['R_sh']) - 1)
    for des in [d['designs']] + [rd(H3 / 'hravatar' / s / 'design.json')['designs'][t] for t in ('t144', 't208')]:
        n += 1; same += des['S_sh'] == des['R_sh']
res['HRAvatar (176 bits)'] = (v, same, n)

v, same, n = [], 0, 0
for s in GA:
    d = rd(H / 'ga/eval' / s / 'design.json'); R = d['sens_shared']['R']
    v.append(J(R, d['table'], d['designs']['b10_S_sh']) / J(R, d['table'], d['designs']['b10_R_sh']) - 1)
    for r in ('b10', 'b12'):
        n += 1; same += d['designs'][f'{r}_S_sh'] == d['designs'][f'{r}_R_sh']
    b8 = rd(H3 / 'ga' / s / 'design.json')['designs']['b8']; n += 1; same += b8['S_sh'] == b8['R_sh']
res['GaussianAvatars (590 bits)'] = (v, same, n)

v, same, n = [], 0, 0
for s in SC:
    d = rd(R4 / 'eval' / s / 'design.json'); tab = rd(R4 / 'sens' / s / 'table.json'); R = d['sens_shared']['R']
    v.append(J(R, tab, d['designs']['b10']['S_sh']) / J(R, tab, d['designs']['b10']['R_sh']) - 1)
    for t in ('b8', 'b10', 'b12'):
        n += 1; same += d['designs'][t]['S_sh'] == d['designs'][t]['R_sh']
res['Relightable scenes (660 bits)'] = (v, same, n)

for k, (v, same, n) in res.items():
    print(f'{k:30s} predicted extra response distortion of S: mean {100 * np.mean(v):+.1f}% (range {100 * min(v):+.1f} to {100 * max(v):+.1f}%); '
          f'identical S/R schedules {same}/{n}')

if len(sys.argv) > 2:   # measured counterpart at the same (middle) rate
    import csv
    from collections import defaultdict
    v = defaultdict(dict)
    for r in csv.DictReader(open(Path(sys.argv[2]) / 'units.csv')):
        v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
    for a, rate, units in [('HRAvatar', '176', HR), ('GaussianAvatars', 'b10', GA), ('R3DG', 'b10', SC)]:
        m = [v[(a, u, rate)]['S_sh'] / v[(a, u, rate)]['R_sh'] - 1 for u in units]
        print(f'{a:30s} measured extra response error of S at the same rate: mean {100 * np.mean(m):+.1f}% '
              f'(range {100 * min(m):+.1f} to {100 * max(m):+.1f}%)')
