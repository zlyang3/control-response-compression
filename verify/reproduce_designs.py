"""Offline check: recompute every sensitivity and every bit schedule of the paper from stored calibration runs and
quantization-error tables, and compare with the schedules that were rendered and evaluated.

No GPU and no renderer needed. Usage:
    python verify/reproduce_designs.py <results root>
where <results root> holds the experiment folders written by the original runs (allocation_headroom_h2_20261118, rate_tiers_h3_20261118,
multicontrol_h6_20261118, r3dg_allocation_h4b_20261119, r3dg_allocation_h4_20261118).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import allocation as A, sensitivity as S  # noqa: E402
from crc.protocol import HRAVATAR as HR, GAUSSIANAVATARS as GA, R3DG  # noqa: E402

root = Path(sys.argv[1])
rd = lambda p: json.loads(Path(p).read_text())
checked = {'schedules': 0, 'sensitivities': 0}
fail = []


def same_sens(a, b, where):
    for q in a:
        for g in a[q]:
            checked['sensitivities'] += 1
            if abs(a[q][g] - b[q][g]) > 1e-12 * max(1.0, abs(b[q][g])):
                fail.append((where, 'sens', q, g, a[q][g], b[q][g]))


def same(designs, stored, where):
    for n, p in designs.items():
        checked['schedules'] += 1
        if p != stored[n]:
            fail.append((where, n, p, stored[n]))


def table(d):
    return {int(b): v for b, v in d.items()}


# ---------------------------------------------------------------- HRAvatar: 176 (H2'), 144 / 152 / 208 (H3), multi-control (H6)
H2 = root / 'allocation_headroom_h2_20261118/hravatar'
sig = list(HR['signals'])
hr_sens = {u: rd(H2 / 'sens' / u / 'results.json') for u in HR['development'] + HR['evaluation']}
for u, r in hr_sens.items():   # sensitivities recomputed from the six stored runs per group
    for g in HR['groups']:
        recomputed = S.sensitivities_from_runs(r['groups'][g]['runs'], HR['signals'])
        same_sens({q: {g: recomputed[q]} for q in sig}, {q: {g: r['groups'][g]['s'][q]} for q in sig}, f'HR {u}')
shared = S.shared(hr_sens, HR['development'], HR['groups'], sig)
for u in HR['evaluation']:
    d = rd(H2 / 'eval' / u / 'design.json'); tab = table(d['table'])
    own = S.own(hr_sens[u], HR['groups'], sig)
    same_sens(own, d['sens_id'], f'HR {u} own'); same_sens(shared, d['sens_shared'], f'HR {u} shared')
    des = A.designs_at_budget(tab, HR['channels'], 176, own, shared, signals=sig, reference=('U', A.uniform(HR['groups'], 11)))
    same(des, d['designs'], f'HR {u} 176')
    h3 = rd(root / 'rate_tiers_h3_20261118/hravatar' / u / 'design.json'); l1 = table(h3['l1_table'])
    for tier, (budget, base, ub) in HR['rates'].items():
        if tier == 't176':
            continue
        ref = (base, A.uniform(HR['groups'], ub) if ub else A.codec_heuristic(HR['groups']))
        des = A.designs_at_budget(tab, HR['channels'], budget, own, shared, signals=['S', 'R'], l1_table=l1, reference=ref)
        same(des, h3['designs'][tier], f'HR {u} {tier}')
    h6 = rd(root / 'multicontrol_h6_20261118/hravatar' / u / 'design.json')
    for v, sens in [('id', own), ('sh', shared)]:
        m, _ = A.mixed_sensitivity(sens, tab, HR['groups'])
        same({f'M_{v}': A.allocate(A.weighted_cost(m, tab, HR['groups']), HR['channels'], 176)}, h6['designs'], f'HR {u} H6')

# ---------------------------------------------------------------- GaussianAvatars: 590 / 708 (H2'), 472 / 496 (H3)
G2 = root / 'allocation_headroom_h2_20261118/ga'
ga_sens = {u: rd(G2 / 'sens' / u / 'results.json') for u in GA['development'] + GA['evaluation']}
for u, r in ga_sens.items():
    for g in GA['groups']:
        recomputed = S.sensitivities_from_runs(r['groups'][g]['runs'], GA['signals'])
        same_sens({q: {g: recomputed[q]} for q in GA['signals']}, {q: {g: r['groups'][g]['s'][q]} for q in GA['signals']}, f'GA {u}')
shared = S.shared(ga_sens, GA['development'], GA['groups'], GA['signals'])
for u in GA['evaluation']:
    d = rd(G2 / 'eval' / u / 'design.json'); tab = table(d['table'])
    own = S.own(ga_sens[u], GA['groups'], GA['signals'])
    same_sens(own, d['sens_id'], f'GA {u} own'); same_sens(shared, d['sens_shared'], f'GA {u} shared')
    for r in (10, 12):
        budget = GA['rates'][f'b{r}'][0]
        des = A.designs_at_budget(tab, GA['channels'], budget, own, shared, reference=('U', A.uniform(GA['groups'], r)))
        same({f'b{r}_{k}': v for k, v in des.items()}, d['designs'], f'GA {u} b{r}')
    h3 = rd(root / 'rate_tiers_h3_20261118/ga' / u / 'design.json'); l1 = table(h3['l1_table'])
    for tier in ('b8', 'bH'):
        budget, base, ub = GA['rates'][tier]
        ref = (base, A.uniform(GA['groups'], ub) if ub else A.codec_heuristic(GA['groups']))
        same(A.designs_at_budget(tab, GA['channels'], budget, own, shared, l1_table=l1, reference=ref), h3['designs'][tier], f'GA {u} {tier}')

# ---------------------------------------------------------------- R3DG: stored-tensor groups (H4b) and one merged group (H4); leave-one-scene-out
for tag, folder, groups, channels in [('R3DG stored', 'r3dg_allocation_h4b_20261119', R3DG['groups'], R3DG['channels']),
                                      ('R3DG merged', 'r3dg_allocation_h4_20261118', R3DG['merged_groups'], R3DG['merged_channels'])]:
    base_dir = root / folder; scenes = list(R3DG['scenes'])
    rs = {s: rd(base_dir / 'sens' / s / 'results.json') for s in scenes}
    for s, r in rs.items():
        for g in groups:
            recomputed = S.sensitivities_from_runs(r['groups'][g]['runs'], R3DG['signals'])
            same_sens({q: {g: recomputed[q]} for q in 'SR'}, {q: {g: r['groups'][g]['s'][q]} for q in 'SR'}, f'{tag} {s}')
    for s in scenes:
        tab = table(rd(base_dir / 'sens' / s / 'table.json'))
        own = S.own(rs[s], groups, 'SR'); shared = S.shared(rs, [x for x in scenes if x != s], groups, 'SR')
        stored = rd(base_dir / 'eval' / s / 'design.json')['designs']
        for tier, (budget, base, ub) in R3DG['rates'].items():
            ref = (base, A.uniform(groups, ub) if ub else A.codec_heuristic(groups))
            l1 = {b: tab[b]['l1'] for b in tab}
            same(A.designs_at_budget(tab, channels, budget, own, shared, l1_table=l1, reference=ref, groups=groups), stored[tier], f'{tag} {s} {tier}')

print(json.dumps(checked), 'mismatches:', len(fail))
for f in fail[:20]:
    print('MISMATCH', f)
sys.exit(1 if fail else 0)
