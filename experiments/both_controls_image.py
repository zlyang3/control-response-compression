"""Image-guided design that sees the same controls as the response design (design B).

    python experiments/both_controls_image.py <stored results root> hravatar <identities...>    (avatar environment)
    python experiments/both_controls_image.py <stored results root> r3dg     <scenes...>        (R3DG environment)

S measures image error under the source control only, while R measures the change of the render between the source and
the changed calibration control. B separates the two: its sensitivity is the mean of the image errors under the source
and the changed calibration controls, from the same six perturbation runs per group as S and R (the stored runs record
both image errors, so no new calibration is rendered). B is solved with the same exact solver at the uniform-budget rates
and evaluated on the held-out controls. On GaussianAvatars S already averages image error over the anchor and the later
calibration frames, so it is design B there and nothing is run.

A B schedule identical to a stored schedule reuses that schedule's stored metrics; otherwise it is rendered. Uniform bits
at the middle rate are rendered again as a check of the back-end against the stored result.

Outputs: <outputs>/both_controls/<asset>/<unit>/summary.json
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crc import allocation as A, config  # noqa: E402

root, asset, units = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rd = lambda p: json.loads(Path(p).read_text())
val = lambda v: v['mae'] if isinstance(v, dict) else v


def b_sens(res, groups, keys):
    """Per-group sensitivity of the mean image error under the source and the changed calibration controls."""
    return {g: float(np.mean([0.5 * (val(r['metrics'][keys[0]]) + val(r['metrics'][keys[1]])) / r['realized']
                              for r in res['groups'][g]['runs']])) for g in groups}


def b_designs(tab, sens_id, sens_sh, groups, channels, budget):
    return {'B_id': A.allocate(A.weighted_cost(sens_id, tab, groups), channels, budget, groups),
            'B_sh': A.allocate(A.weighted_cost(sens_sh, tab, groups), channels, budget, groups)}


def match(p, stored):
    for n in ['U', 'S_sh', 'S_id', 'R_sh', 'R_id', 'P', 'P_L1']:
        if n in stored and stored[n] == p:
            return n
    return None


table = lambda d: {int(b): v for b, v in d.items()}

if asset == 'hravatar':
    import hravatar as X
    from crc.assets.hravatar.backend import HRAvatar
    from crc.protocol import HRAVATAR as P
    G, CH = P['groups'], P['channels']
    H2, H3 = root / 'allocation_headroom_h2_20261118/hravatar', root / 'rate_tiers_h3_20261118/hravatar'
    keys = ('captured', 'relight_image')
    sens = {u: rd(H2 / 'sens' / u / 'results.json') for u in P['development'] + units}
    shared = {g: float(np.mean([b_sens(sens[u], G, keys)[g] for u in P['development']])) for g in G}
    hr = HRAvatar()
    for s in units:
        tab = table(rd(H2 / 'eval' / s / 'design.json')['table']); own = b_sens(sens[s], G, keys)
        stored = {'t176': rd(H2 / 'eval' / s / 'design.json')['designs'],
                  't144': rd(H3 / s / 'design.json')['designs']['t144'], 't208': rd(H3 / s / 'design.json')['designs']['t208']}
        j = rd(H2 / 'eval' / s / 'judge' / 'results.json'); al = j.get('_alias', {})
        sm = {'t176': {n: j[al.get(n, n)]['metrics'] for n in set(al) | {n for n in j if not n.startswith('_')}}}
        for t in ('t144', 't208'):
            k = rd(H3 / s / t / 'results.json'); sm[t] = {n: k['res'][k['alias'][n]]['metrics'] for n in k['alias']}
        summ, allocs = {'sens_id': own, 'sens_shared': shared}, {'t176_U': A.uniform(G, 11)}
        for t, budget in [('t144', 144), ('t176', 176), ('t208', 208)]:
            for n, p in b_designs(tab, own, shared, G, CH, budget).items():
                m = match(p, stored[t]); summ[f'{t}_{n}'] = dict(schedule=p, same_as=m)
                if m is None:
                    allocs[f'{t}_{n}'] = p
        rdir = hr.paths.outputs / 'both_controls' / 'hravatar' / s
        shutil.rmtree(rdir, ignore_errors=True); rdir.parent.mkdir(parents=True, exist_ok=True)
        res = {}
        if len(allocs) > 1:   # render only when some B schedule is new
            res = X.render_set(hr, s, allocs, rdir, P['evaluation_controls'], P['dynamic_bits'], pad=False)
            nu, ou = res['t176_U']['metrics']['mv_relight_delta']['mae'], sm['t176']['U']['mv_relight_delta']['mae']
            summ['check_U176'] = dict(new=nu, stored=ou, rel_diff=abs(nu - ou) / ou)
        rdir.mkdir(parents=True, exist_ok=True)
        for k, e in summ.items():
            if k.startswith('t') and 'schedule' in e:
                t = k.split('_')[0]
                e['metrics'] = sm[t][e['same_as']] if e['same_as'] else res[k]['metrics']
        (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, summ.get('check_U176'), flush=True)
elif asset == 'r3dg':
    import torch  # noqa: F401
    import r3dg as X
    from crc.protocol import R3DG as P
    G, CH = P['groups'], P['channels']; scenes = list(P['scenes'])
    H4B, H4 = root / 'r3dg_allocation_h4b_20261119', root / 'r3dg_allocation_h4_20261118'
    keys = ('image_original', 'relight_image')
    sens = {s: rd(H4B / 'sens' / s / 'results.json') for s in scenes}
    bs = {s: b_sens(sens[s], G, keys) for s in scenes}
    out_root = config.load().out('both_controls', 'r3dg')
    for s in units:
        tab = table(rd(H4B / 'sens' / s / 'table.json')); own = bs[s]
        shared = {g: float(np.mean([bs[x][g] for x in scenes if x != s])) for g in G}
        stored = rd(H4B / 'eval' / s / 'design.json')['designs']; sm = rd(H4B / 'eval' / s / 'results.json')
        summ, des = {'sens_id': own, 'sens_shared': shared}, {'b10': {'U': A.uniform(G, 10)}}
        for t, (budget, _, _) in [(t, P['rates'][t]) for t in ('b8', 'b10', 'b12')]:
            for n, p in b_designs(tab, own, shared, G, CH, budget).items():
                m = match(p, stored[t]); summ[f'{t}_{n}'] = dict(schedule=p, same_as=m)
                if m is None:
                    des.setdefault(t, {})[n] = p
        cal = out_root / 'calibration' / s; cal.mkdir(parents=True, exist_ok=True)
        shutil.copy2(H4 / 'sens' / s / 'teacher_visibility.pt', cal / 'teacher_visibility.pt')   # as in verify/rerender_r3dg.py
        d = out_root / 'designs'; d.mkdir(parents=True, exist_ok=True); (d / f'{s}.json').write_text(json.dumps({'designs': des}))
        shutil.rmtree(out_root / 'evaluation' / s, ignore_errors=True)
        res = X.evaluate(out_root, s, 'stored', False)
        for k, e in summ.items():
            if k.startswith('b'):
                t, n = k.split('_', 1)
                e['metrics'] = sm[t][e['same_as']]['metrics'] if e['same_as'] else res[t][n]['metrics']
        nu, ou = res['b10']['U']['metrics']['relight_delta'], sm['b10']['U']['metrics']['relight_delta']
        summ['check_U_b10'] = dict(new=nu, stored=ou, rel_diff=abs(nu - ou) / ou)
        rdir = out_root / 'summary' / s; rdir.mkdir(parents=True, exist_ok=True)
        (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, summ['check_U_b10'], flush=True)
else:
    raise SystemExit('asset must be hravatar or r3dg')
