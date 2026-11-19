"""Headline statistics of the paper from the collected CSV files.

    python analysis/paper_statistics.py <collect dir> <out.json>

Pooled over the uniform-budget rates, identity- or scene-level 95% bootstrap intervals (crc.stats):
  vs_uniform   change of each design relative to uniform bits         (Fig. 3a, Supplementary Table S13)
  r_vs_s       reduction of R relative to S, own and shared           (Fig. 4a)
  shared_cost  change when a design uses shared instead of own        (Fig. 4b)
  heuristic    reduction relative to the codec heuristic at its rate  (Fig. 5c)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import stats  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rec = stats.read_records(csv.DictReader(open(src / 'units.csv')))
ASSETS = ['HRAvatar', 'GaussianAvatars', 'R3DG']
res = {'vs_uniform': {}, 'r_vs_s': {}, 'shared_cost': {}, 'heuristic': {}}

for a in ASSETS:
    for d in ['R_sh', 'S_sh', 'R_id', 'P', 'P_L1']:
        um = stats.unit_means(rec, a, lambda e, d=d: e[d] / e['U'] - 1)
        if len(um):
            res['vs_uniform'][f'{a}|{d}'] = dict(mean=float(um.mean()), ci=stats.bootstrap_ci(um), n_units=int(len(um)))
    for k in ['id', 'sh']:
        res['r_vs_s'][f'{a}|{k}'] = stats.pooled_reduction(rec, a, f'R_{k}', f'S_{k}')
    for q in ['S', 'R']:
        um = stats.unit_means(rec, a, lambda e, q=q: e[f'{q}_sh'] / e[f'{q}_id'] - 1)
        res['shared_cost'][f'{a}|{q}'] = dict(mean_change=float(um.mean()), ci_identity_level=stats.bootstrap_ci(um), n_units=int(len(um)))

h = defaultdict(dict)
for r in csv.DictReader(open(src / 'heuristic.csv')):
    h[(r['asset'], r['unit'])][r['design']] = float(r['resp'])
for a in ASSETS:
    for q in ['S', 'R']:
        red = np.array([1 - e[f'{q}_sh'] / e['H'] for (aa, _), e in h.items() if aa == a])
        res['heuristic'][f'{a}|{q}_sh'] = dict(mean_reduction=float(red.mean()), ci=stats.bootstrap_ci(red), n=int(len(red)))

out.write_text(json.dumps(res, indent=1))
for sec, d in res.items():
    for k, v in d.items():
        m = v.get('mean', v.get('mean_reduction', v.get('mean_change')))
        print(f'{sec:12s} {k:24s} {m * 100:+7.1f}%')
