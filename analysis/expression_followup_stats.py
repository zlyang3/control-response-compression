"""Statistics of the two expression follow-ups (Results section 2, Supplementary Section S4).

    python analysis/expression_followup_stats.py <results root> <out.json>

1. HRAvatar under expression at fixed light: the expression-response design (Rx) against the captured-view image design
   (S), which on HRAvatar already averages image error over both calibration expression frames. 176 bits from the
   headroom stage, 144 and 208 bits from experiments/hr_expression_rates.py (folder hr_expression_rates_20261123).
2. GaussianAvatars geometry swap at 472 / 590 / 708 bits (experiments/geometry_swap.py, folder geometry_swap_20261123):
   expression-response error of S with groups set to the response design's depths, relative to R and to S.

Pooled change: mean over identities of the per-identity mean (over rates) of a/b - 1, with the identity-level bootstrap
interval of crc.stats. Gap closed: (S - X) / (S - R) on the mean error over identities, per rate.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import stats  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
rd = lambda p: json.loads(Path(p).read_text())
H2, HX, GS = root / 'allocation_headroom_h2_20261118', root / 'hr_expression_rates_20261123', root / 'geometry_swap_20261123'


def pooled(units, rates, get, a, b):
    per = [float(np.mean([get(u, r, a) / get(u, r, b) for r in rates])) - 1 for u in units]
    return dict(mean=float(np.mean(per)), ci=[float(c) for c in stats.bootstrap_ci(per)],
                units_better=int(sum(p < 0 for p in per)), n=len(per))


# ---------- 1. HRAvatar expression
hr = {}
for d in sorted((H2 / 'hravatar' / 'eval').iterdir()):
    j = rd(d / 'judge' / 'results.json'); al = j['_alias']
    hr[(d.name, 't176')] = {x: {k: j[al[x]]['metrics']['mv_' + m]['mae'] for k, m in
                                [('expr', 'expression_delta'), ('relight', 'relight_delta'), ('captured', 'captured')]}
                            for x in ['U', 'S_id', 'S_sh', 'R_sh', 'Rx_id', 'Rx_sh']}
checks = {}
for rate in ['t144', 't208']:
    for d in sorted((HX / rate).iterdir()):
        s = rd(d / 'summary.json')
        checks[f'{rate}/{d.name}'] = s['_check']['S_sh_rel_diff']
        e = {x: s[x] for x in ['Rx_sh', 'Rx_id']}
        e.update({x: s[x + '_stored'] for x in ['S_id', 'S_sh', 'R_sh', 'U']})
        hr[(d.name, rate)] = e
hu = sorted({u for u, _ in hr}); hrates = ['t144', 't176', 't208']
assert all((u, r) in hr for u in hu for r in hrates), 'missing HRAvatar unit'
g = lambda metric: (lambda u, r, x: hr[(u, r)][x][metric])
res = dict(hravatar_expression=dict(
    backend_check_max_rel_diff=max(checks.values()), n_checks=len(checks),
    pooled={f'{a}_vs_{b}|{m}': pooled(hu, hrates, g(m), a, b) for a, b, m in
            [('Rx_sh', 'S_sh', 'expr'), ('Rx_id', 'S_id', 'expr'), ('R_sh', 'S_sh', 'expr'), ('Rx_sh', 'U', 'expr'),
             ('S_sh', 'U', 'expr'), ('Rx_sh', 'S_sh', 'relight'), ('Rx_sh', 'S_sh', 'captured')]},
    per_rate={r: {f'{a}_vs_{b}': pooled(hu, [r], g('expr'), a, b) for a, b in [('Rx_sh', 'S_sh'), ('Rx_id', 'S_id')]}
              for r in hrates}))

# ---------- 2. GaussianAvatars geometry swap
V = ['S', 'S+dc', 'S+xyz', 'S+rot', 'S+geo', 'R-rot', 'R']
ga, gchecks, gaps, extra_bits = {}, {}, {}, {}
grates = ['b8', 'b10', 'b12']
for r in grates:
    for d in sorted((GS / r).iterdir()):
        s = rd(d / 'summary.json')
        gchecks[f'{r}/{d.name}'] = s['_check']['rel_diff']
        ga[(d.name, r)] = {v: s[v]['expr'] for v in V}
        extra_bits[f'{r}/{d.name}'] = {v: s[v]['bits'] - s['S']['bits'] for v in V}
    us = sorted(u for u, rr in ga if rr == r)
    m = {v: float(np.mean([ga[(u, r)][v] for u in us])) for v in V}
    gaps[r] = {v: (m['S'] - m[v]) / (m['S'] - m['R']) for v in V}
gu = sorted({u for u, _ in ga})
assert all((u, r) in ga for u in gu for r in grates), 'missing GaussianAvatars unit'
gg = lambda u, r, x: ga[(u, r)][x]
res['ga_geometry_swap'] = dict(
    backend_check_max_rel_diff=max(gchecks.values()), n_checks=len(gchecks),
    pooled_vs_R={v: pooled(gu, grates, gg, v, 'R') for v in V},
    pooled_vs_S={v: pooled(gu, grates, gg, v, 'S') for v in V},
    per_rate_vs_R={r: {v: pooled(gu, [r], gg, v, 'R') for v in V} for r in grates},
    gap_closed=gaps, extra_bits_per_gaussian=extra_bits)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1) + '\n')

f = lambda x: f"{100*x['mean']:+.1f}% [{100*x['ci'][0]:+.1f}, {100*x['ci'][1]:+.1f}], better in {x['units_better']}/{x['n']}"
h = res['hravatar_expression']
print(f"HRAvatar expression ({h['n_checks']} back-end checks, max rel. diff {h['backend_check_max_rel_diff']:.1e})")
for k, v in h['pooled'].items():
    print(f'  {k:28s} {f(v)}')
for r, d in h['per_rate'].items():
    print(f'  {r}: ' + '; '.join(f'{k} {f(v)}' for k, v in d.items()))
q = res['ga_geometry_swap']
print(f"GaussianAvatars geometry swap ({q['n_checks']} back-end checks, max rel. diff {q['backend_check_max_rel_diff']:.1e})")
for v in V:
    print(f"  {v:6s} vs R {f(q['pooled_vs_R'][v])}   vs S {f(q['pooled_vs_S'][v])}   gap closed "
          + ' '.join(f"{r}:{100*q['gap_closed'][r][v]:.0f}%" for r in grates))
