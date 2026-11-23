"""Collect per-unit response errors from experiment outputs into flat CSV files (read-only on the results).

    python analysis/collect.py <results root> <out dir>

writes
  units.csv      asset, unit, rate, design, resp   designs at the uniform-budget rates (Figs. 3-4, Extended Data Table 1, Supplementary Tables S2-S4, S13)
  heuristic.csv  asset, unit, design, resp         designs at the codec-heuristic rate (Fig. 5c)
  r3dg.csv       set, unit, tier, design, resp     R3DG under both groupings and the re-traced visibility check (Fig. 6)
  fcgs.csv       level, unit, design, expr, relight, complete_bytes   GSCodec designs and FC-GS on HRAvatar (Fig. 5a,b)
"""
import csv
import glob
import json
import os
import sys
from pathlib import Path

R, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
D = ['U', 'P', 'P_L1', 'S_id', 'S_sh', 'R_id', 'R_sh']
H2, H3 = R + '/allocation_headroom_h2_20261118', R + '/rate_tiers_h3_20261118'
H4, H4B = R + '/r3dg_allocation_h4_20261118', R + '/r3dg_allocation_h4b_20261119'
PL = R + '/pl1_fill_20261122'   # P_L1 at HRAvatar 176 and GaussianAvatars 590 / 708 bits (experiments/pl1_fill.py)


def resolve(path):
    """Result files store each distinct schedule once; designs with identical schedules point to it through an alias map."""
    j = json.load(open(path))
    if 'res' in j:
        return {n: j['res'][j['alias'][n]] for n in j['alias']}
    al = j.get('_alias', {k: k for k in j if not k.startswith('_')})
    return {n: j[al[n]] for n in al}


def mae(e, k):
    m = e['metrics'][k]
    return m['mae'] if isinstance(m, dict) else m


def write(name, header, rows):
    with open(OUT / name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(name, len(rows), 'rows')


# ---------------------------------------------------------------- uniform-budget rates
rows = []
for s in sorted(os.listdir(H3 + '/hravatar')):
    for t in ['t144', 't208']:
        p = f'{H3}/hravatar/{s}/{t}/results.json'
        if os.path.exists(p):
            e = resolve(p); rows += [('HRAvatar', s, t[1:], n, mae(e[n], 'mv_relight_delta')) for n in D if n in e]
    p = f'{H2}/hravatar/eval/{s}/judge/results.json'
    if os.path.exists(p):
        e = resolve(p); rows += [('HRAvatar', s, '176', n, mae(e[n], 'mv_relight_delta')) for n in D if n in e]
for p in sorted(glob.glob(H3 + '/ga/*/b8/results.json')):
    s = p.split('/')[-3]; j = json.load(open(p)); res, al = j['res'], j['alias']
    rows += [('GaussianAvatars', s, 'b8', n, res[al[n]]['mv_expression_delta']) for n in D if n in al]
for s in sorted(os.listdir(H2 + '/ga/eval')):
    Rj = json.load(open(f'{H2}/ga/eval/{s}/judge/results.json')); Dj = json.load(open(f'{H2}/ga/eval/{s}/design.json'))['designs']
    for t in ['b10', 'b12']:
        for n in D:
            k = f'{t}_{n}'
            if k not in Dj:
                continue
            if k not in Rj:   # duplicates were stored once; resolve by identical schedule
                m = [q for q, v in Rj.items() if 'same_as' not in v and v['schedule'] == Dj[k]]; assert len(m) == 1, (s, k, m); k = m[0]
            r = Rj[k]; r = Rj[r['same_as']] if 'same_as' in r else r
            rows.append(('GaussianAvatars', s, t, n, r['mv_expression_delta']))
for p in sorted(glob.glob(PL + '/hravatar/t176/*/summary.json')):
    rows.append(('HRAvatar', p.split('/')[-2], '176', 'P_L1', json.load(open(p))['P_L1']))
for t in ['b10', 'b12']:
    for p in sorted(glob.glob(f'{PL}/gaussianavatars/{t}/*/summary.json')):
        rows.append(('GaussianAvatars', p.split('/')[-2], t, 'P_L1', json.load(open(p))['P_L1']))
for s in sorted(os.listdir(H4B + '/eval')):
    j = json.load(open(f'{H4B}/eval/{s}/results.json'))
    rows += [('R3DG', s, t, n, j[t][n]['metrics']['relight_delta']) for t in ['b8', 'b10', 'b12'] for n in D if n in j[t]]
write('units.csv', ['asset', 'unit', 'rate', 'design', 'resp'], rows)

# ---------------------------------------------------------------- codec-heuristic rate
rows = []; DH = ['H', 'S_sh', 'R_sh', 'S_id', 'R_id']
for s in sorted(os.listdir(H3 + '/hravatar')):
    p = f'{H3}/hravatar/{s}/t152/results.json'
    if os.path.exists(p):
        j = json.load(open(p)); rows += [('HRAvatar', s, n, j['res'][j['alias'][n]]['metrics']['mv_relight_delta']['mae']) for n in DH if n in j['alias']]
for s in sorted(os.listdir(H3 + '/ga')):
    p = f'{H3}/ga/{s}/bH/results.json'
    if os.path.exists(p):
        j = json.load(open(p)); rows += [('GaussianAvatars', s, n, j['res'][j['alias'][n]]['mv_expression_delta']) for n in DH if n in j['alias']]
for s in sorted(os.listdir(H4B + '/eval')):
    j = json.load(open(f'{H4B}/eval/{s}/results.json'))['bH']; rows += [('R3DG', s, n, j[n]['metrics']['relight_delta']) for n in DH if n in j]
write('heuristic.csv', ['asset', 'unit', 'design', 'resp'], rows)

# ---------------------------------------------------------------- R3DG groupings and re-traced visibility
rows = []
for tag, d in [('merged', H4), ('native', H4B)]:
    for s in sorted(os.listdir(f'{d}/eval')):
        j = json.load(open(f'{d}/eval/{s}/results.json'))
        for t, dd in j.items():
            for n, e in dd.items():
                rows.append((tag, s, t, n, e['metrics']['relight_delta']))
for s in sorted(os.listdir(f'{H4}/retrace')):
    j = json.load(open(f'{H4}/retrace/{s}/results.json'))
    for n, reps in j.items():
        if isinstance(reps, list):
            for i, m in enumerate(reps):
                rows.append(('retrace', s, f'rep{i}', n, m['relight_delta']))
write('r3dg.csv', ['set', 'unit', 'tier', 'design', 'resp'], rows)

# ---------------------------------------------------------------- GSCodec designs and FC-GS at the three storage levels (Fig. 5a,b)
H5 = R + '/fcgs_placement_h5_20261118'
FM, FE = R + '/hr_fcgs_multiview_mid_20261112', R + '/hr_fcgs_endpoints_20261112'
rows = []
for s in sorted(os.listdir(H2 + '/hravatar/eval')):
    for level in ['low', 'middle', 'high']:   # dynamic attributes at 8 / 10 / 12 bits; the middle level is the 176-bit stage
        e = resolve(f'{H2}/hravatar/eval/{s}/judge/results.json' if level == 'middle' else f'{H5}/hravatar/{s}/{level}/results.json')
        rows += [(level, s, n, mae(e[n], 'mv_expression_delta'), mae(e[n], 'mv_relight_delta'), e[n]['complete_bytes'])
                 for n in ['U', 'S_sh', 'R_sh', 'R_id']]
        if level == 'middle':
            m = json.load(open(f'{FM}/{s}/metrics.json')); size = json.load(open(f'{FM}/{s}/protocol.json'))['registry']['complete_bytes']
        else:
            m = json.load(open(f'{FE}/{level}/evaluation/{s}/metrics.json')); size = json.load(open(f'{FE}/{level}/evaluation/{s}/registry.json'))['complete_bytes']
        rows.append((level, s, 'FCGS', sum(v['expression_delta'] for v in m.values()) / len(m), sum(v['relight_delta'] for v in m.values()) / len(m), size))
write('fcgs.csv', ['level', 'unit', 'design', 'expr', 'relight', 'complete_bytes'], rows)
