"""HRAvatar experiments (relighting response; expression response for the multi-control objective).

    python experiments/hravatar.py calibrate <identities...>      sensitivities on the calibration controls (development and evaluation identities)
    python experiments/hravatar.py design    <identities...>      error tables and all designs at 144 / 152 / 176 / 208 bits
    python experiments/hravatar.py evaluate  <identities...> --rate t176 [--designs U R_sh ...] [--dynamic-bits 10] [--lpips]
    python experiments/hravatar.py headroom  <identities...>      local search from the own response design (Fig. 3b)

Outputs under <outputs>/hravatar/: calibration/<id>/results.json, designs/<id>.json, evaluation/<rate>/<id>/results.json,
headroom/<id>/. `evaluate` pads every design's packet to the largest one, so all designs have equal complete storage.
"""
import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import allocation as A, metrics as M, sensitivity as S  # noqa: E402
from crc.assets.hravatar.backend import HRAvatar, DOMAIN  # noqa: E402
from crc.protocol import HRAVATAR as P  # noqa: E402

G, CH = P['groups'], P['channels']


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=1))


def calibrate(hr: HRAvatar, s: str):
    out = hr.paths.outputs / 'hravatar' / 'calibration' / s; out.mkdir(parents=True, exist_ok=False); scratch = out / '_scratch'
    t = hr.read_model(hr.teacher(s))
    tab = hr.error_table(s, scratch, t); save(out / 'table.json', {str(b): v for b, v in tab.items()})
    ref = tab[P['reference_bits']]['e']
    spec = dict(P['calibration'], yaw_degrees=[0])
    tdir = hr.render(s, hr.teacher(s), scratch / 'teacher', spec, t['opacity'])

    def render_metrics(g, vals):
        mdir = scratch / f'model_{g}'; hr.write_perturbed(hr.teacher(s), mdir, g, vals)
        dest = hr.render(s, mdir, scratch / f'render_{g}', spec, vals if g == 'opacity' else t['opacity'])
        m = M.hravatar_score(tdir / 'yaw_0', dest / 'yaw_0', spec); shutil.rmtree(mdir); shutil.rmtree(dest)
        assert m['relight_delta']['mae'] > 0 or m['expression_delta']['mae'] > 0, 'perturbed model was not loaded'
        return m

    res = S.calibrate(G, t, DOMAIN, ref, P['seeds'], render_metrics, P['signals'])
    res['calibration'] = P['calibration']; save(out / 'results.json', res)
    shutil.rmtree(scratch, ignore_errors=True)


def design(hr: HRAvatar, s: str):
    cal = hr.paths.outputs / 'hravatar' / 'calibration'
    rs = {u: json.loads((cal / u / 'results.json').read_text()) for u in P['development'] + [s]}
    tab = {int(b): v for b, v in json.loads((cal / s / 'table.json').read_text()).items()}
    sig = list(P['signals'])
    own, shared = S.own(rs[s], G, sig), S.shared(rs, P['development'], G, sig)
    l1 = {b: tab[b]['l1'] for b in tab}
    designs = {}
    for rate, (budget, base, ub) in P['rates'].items():
        ref = (base, A.uniform(G, ub) if ub else A.codec_heuristic(G))
        designs[rate] = A.designs_at_budget(tab, CH, budget, own, shared, signals=sig if rate == 't176' else ['S', 'R'],
                                            l1_table=None if rate == 't176' else l1, reference=ref)
    for v, sens in [('id', own), ('sh', shared)]:   # multi-control objective (Supplementary Section S6)
        m, _ = A.mixed_sensitivity(sens, tab, G)
        designs['t176'][f'M_{v}'] = A.allocate(A.weighted_cost(m, tab, G), CH, 176)
    save(hr.paths.outputs / 'hravatar' / 'designs' / f'{s}.json', dict(sens_id=own, sens_shared=shared, designs=designs))


_LP = None


def lpips_dir(tdir, pdir, spec):
    global _LP
    import torch, lpips
    if _LP is None:
        _LP = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    out = {}
    with torch.no_grad():
        for kind in ['expression_fixed_light'] + ['light_' + l for l in spec['lights']]:
            v = []
            for y in spec['yaw_degrees']:
                for i in range(len(spec['frames'])):
                    a = torch.from_numpy(np.load(tdir / f'yaw_{y}' / kind / f'{i:03d}.npy')).float().cuda()[None] * 2 - 1
                    b = torch.from_numpy(np.load(pdir / f'yaw_{y}' / kind / f'{i:03d}.npy')).float().cuda()[None] * 2 - 1
                    v.append(float(_LP(a, b)))
            out[kind] = float(np.mean(v))
    return {'lpips_captured': out['expression_fixed_light'], 'lpips_relit': float(np.mean([out['light_' + l] for l in spec['lights']]))}


def render_set(hr: HRAvatar, s: str, allocs: dict, rdir: Path, spec: dict, dynamic_bits: int, pad=True, with_lpips=False):
    """Encode each distinct schedule, pad to equal complete storage, decode, render and score against the teacher."""
    rdir.mkdir(parents=True, exist_ok=False); scratch = rdir / '_scratch'
    t = hr.read_model(hr.teacher(s)); tdir = hr.render(s, hr.teacher(s), scratch / 'teacher', spec, t['opacity'])
    dyn = hr.dynamic(s, scratch / 'dynamic', dynamic_bits)
    alias, uniq = {}, {}
    for n, p in allocs.items():
        alias[n] = uniq.setdefault(json.dumps(p, sort_keys=True), n)
    names = sorted(set(alias.values()))
    nat = {n: hr.encode(s, allocs[n], scratch / n, dyn) for n in names}
    target = max(nat.values()); spread = target / min(nat.values()) - 1
    if pad:
        assert spread <= 0.01, ('natural sizes differ by more than 1%', nat)
        for n in names:
            if nat[n] < target:
                hr.pad(scratch / n, target)
    res = {}
    for n in names:
        runtime, d = hr.decode(scratch / n)
        dest = hr.render(s, runtime, scratch / n / 'renders', spec, d['opacity'])
        res[n] = dict(policy=allocs[n], natural_bytes=nat[n], complete_bytes=hr.size(scratch / n), metrics=M.hravatar_multiview(tdir, dest, spec))
        if with_lpips:
            res[n]['lpips'] = lpips_dir(tdir, dest, spec)
        shutil.rmtree(scratch / n); save(rdir / 'results.json', dict(res=res, alias=alias, spread=spread))
        print('evaluated', s, rdir.name, n, flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    return {n: res[alias[n]] for n in alias}


def evaluate(hr: HRAvatar, s: str, rate: str, names, dynamic_bits: int, with_lpips: bool):
    des = json.loads((hr.paths.outputs / 'hravatar' / 'designs' / f'{s}.json').read_text())['designs'][rate]
    allocs = {n: des[n] for n in (names or des)}
    render_set(hr, s, allocs, hr.paths.outputs / 'hravatar' / 'evaluation' / f'{rate}_dyn{dynamic_bits}' / s,
               P['evaluation_controls'], dynamic_bits, with_lpips=with_lpips)


def neighbours(p):
    H = P['headroom']; out = []
    for a, b in itertools.permutations(G, 2):
        for da in range(1, H['max_delta'] + 1):
            for db in range(1, H['max_delta'] + 1):
                if CH[a] * da != CH[b] * db:
                    continue
                q = dict(p); q[a] -= da; q[b] += db
                if min(q.values()) >= 6 and max(q.values()) <= 16:
                    out.append(q)
    return out


def headroom(hr: HRAvatar, s: str):
    """Steepest descent over budget-preserving two-group moves, scored on the evaluation controls at the reference view."""
    H = P['headroom']; out = hr.paths.outputs / 'hravatar' / 'headroom' / s; out.mkdir(parents=True, exist_ok=False)
    des = json.loads((hr.paths.outputs / 'hravatar' / 'designs' / f'{s}.json').read_text())['designs']['t176']
    cur, seen, log = dict(des['R_id']), {}, []

    def ev(pols, tag):
        todo = {f'{tag}_{i}': p for i, p in enumerate(pols) if json.dumps(p, sort_keys=True) not in seen}
        if todo:
            r = render_set(hr, s, todo, out / tag, H['search_controls'], P['dynamic_bits'], pad=False)
            for n, p in todo.items():
                seen[json.dumps(p, sort_keys=True)] = r[n]['metrics']['mv_relight_delta']['mae']
        return [seen[json.dumps(p, sort_keys=True)] for p in pols]

    f0 = ev([cur], 'start')[0]
    for step in range(H['max_steps']):
        nb = neighbours(cur); vals = ev(nb, f'step{step}'); i = int(np.argmin(vals))
        log.append(dict(step=step, n=len(nb), current=cur, f_current=f0, best=nb[i], f_best=vals[i])); save(out / 'search.json', log)
        if vals[i] >= f0:
            break
        cur, f0 = nb[i], vals[i]
    final = {k: des[k] for k in ['U', 'P', 'S_id', 'R_id', 'S_sh', 'R_sh']}; final['O'] = cur
    save(out / 'optimum.json', dict(optimum=cur, f_search=f0, steps=log))
    render_set(hr, s, final, out / 'final', P['evaluation_controls'], P['dynamic_bits'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['calibrate', 'design', 'evaluate', 'headroom']); ap.add_argument('identities', nargs='+')
    ap.add_argument('--rate', default='t176', choices=list(P['rates'])); ap.add_argument('--designs', nargs='*')
    ap.add_argument('--dynamic-bits', type=int, default=P['dynamic_bits']); ap.add_argument('--lpips', action='store_true')
    a = ap.parse_args(); hr = HRAvatar()
    for s in a.identities:
        if a.stage == 'calibrate':
            calibrate(hr, s)
        elif a.stage == 'design':
            design(hr, s)
        elif a.stage == 'evaluate':
            evaluate(hr, s, a.rate, a.designs, a.dynamic_bits, a.lpips)
        else:
            headroom(hr, s)
