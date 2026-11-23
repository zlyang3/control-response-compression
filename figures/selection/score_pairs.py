"""How the examples of Fig. 2 and Extended Data Fig. 1 were chosen: for each candidate control pair of the evaluation
renders, the response error of each design, the ratios R_sh/S_sh and P/U, and the size of the response itself. Examples
were picked from these scores for visibility (Methods); all quantitative statements use the pooled comparisons.

    python figures/selection/score_pairs.py <renders folder>

The renders show the avatars and are not distributed with the results archive.
"""
import numpy as np, json
import sys
Q = sys.argv[1].rstrip('/') + '/'   # renders folder: qualitative_fig_20261119
D = ['U', 'P', 'S_sh', 'R_sh']; out = {}
for s in ['person_0000', 'yufeng']:
    z = np.load(Q + f'hr2_{s}/renders.npz'); f = lambda k: z[k].astype(np.float64); rows = []
    for i, fr in enumerate([29, 67, 113, 161, 211]):
        for L in ['quadrangle_cloudy', 'story_studio_01']:
            r = {n: np.abs((f(f'{n}_{L}_{i}') - f(f'{n}_cap_{i}')) - (f(f'teacher_{L}_{i}') - f(f'teacher_cap_{i}'))).mean() for n in D}
            rows.append(dict(idx=i, frame=fr, light=L, RS=r['R_sh'] / r['S_sh'], PU=r['P'] / r['U'], change=float(np.abs(f(f'teacher_{L}_{i}') - f(f'teacher_cap_{i}')).mean())))
    out['hr_' + s] = rows
for s in ['person_0004', 'person_0000']:
    z = np.load(Q + f'ga_{s}/renders.npz'); f = lambda k: z[k].astype(np.float64); rows = []
    for i in range(1, 5):
        r = {n: np.abs((f(f'{n}_f{i}') - f(f'{n}_f0')) - (f(f'teacher_f{i}') - f('teacher_f0'))).mean() for n in D}
        rows.append(dict(idx=i, RS=r['R_sh'] / r['S_sh'], PU=r['P'] / r['U'], change=float(np.abs(f(f'teacher_f{i}') - f('teacher_f0')).mean())))
    out['ga_' + s] = rows
z = np.load(Q + 'fcgs_person_0000/renders.npz'); f = lambda k: z[k].astype(np.float64); rows = []
for i, fr in enumerate([29, 67, 113, 161, 211]):
    for L in ['quadrangle_cloudy', 'story_studio_01']:
        e = lambda n: np.abs((f(f'{n}_{L}_{i}') - f(f'{n}_cap_{i}')) - (f(f'teacher_{L}_{i}') - f(f'teacher_cap_{i}'))).mean()
        rows.append(dict(idx=i, frame=fr, light=L, **{f'{lv}_{n}': e(f'{lv}_{n}') for lv in ['low', 'middle'] for n in ['U', 'R_sh', 'FCGS']},
                         change=float(np.abs(f(f'teacher_{L}_{i}') - f(f'teacher_cap_{i}')).mean())))
out['fcgs'] = rows
json.dump(out, open(Q + 'pair_scores2.json', 'w'), indent=1)
for k, rows in out.items():
    print(k)
    for r in rows: print('  ', {a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()})
