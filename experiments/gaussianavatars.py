"""GaussianAvatars experiments (expression response).

    python experiments/gaussianavatars.py calibrate <identities...>   error tables and sensitivities (calibration controls)
    python experiments/gaussianavatars.py design    <identities...>   designs at 472 / 496 / 590 / 708 bits
    python experiments/gaussianavatars.py evaluate  <identities...> --rate b10 [--designs U R_sh ...] [--lpips]

Outputs under <outputs>/gaussianavatars/.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import allocation as A, metrics as M, sensitivity as S  # noqa: E402
from crc.assets.gaussianavatars.backend import GaussianAvatars  # noqa: E402
from crc.domains import GaussianAvatarsDomain  # noqa: E402
from crc.protocol import GAUSSIANAVATARS as P  # noqa: E402

G, CH, DOMAIN = P['groups'], P['channels'], GaussianAvatarsDomain()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=1))


def error_table(ga, s, raw, scratch):
    tab = {}
    for b in range(6, 17):
        decp, _ = ga.encode(s, {k: b for k in G}, scratch / f'b{b}')
        from crc.assets.gaussianavatars.backend import read_ply
        dec = read_ply(decp); dec = {k: np.asarray(dec[k], np.float32).reshape(raw[k].shape) for k in G}
        tab[b] = dict(e={k: DOMAIN.err(k, dec[k], raw[k]) for k in G}, param={k: DOMAIN.pnorm(k, dec[k], raw[k]) for k in G},
                      l1={k: float(np.abs(dec[k].astype(np.float64) - raw[k].astype(np.float64)).sum()) for k in G})
        shutil.rmtree(scratch / f'b{b}')
    return tab


def calibrate(ga, s):
    out = ga.paths.outputs / 'gaussianavatars' / 'calibration' / s; out.mkdir(parents=True, exist_ok=False); scratch = out / '_scratch'
    raw = ga.raw_arrays(s); tab = error_table(ga, s, raw, scratch); save(out / 'table.json', {str(b): v for b, v in tab.items()})
    cam = ga.camera(s); c = P['calibration']
    teacher = ga.sequence(ga.teacher(s), cam, c['anchor'], c['frames'])

    def render_metrics(k, vals):
        f = ga.write_variant(scratch / f'variant_{k}', s, {k: vals}); pred = ga.sequence(f, cam, c['anchor'], c['frames']); shutil.rmtree(f.parent)
        e = pred - teacher; m = {'image': float(np.mean(np.abs(e))), 'expression_delta': float(np.mean(np.abs(e[1:] - e[:1])))}
        assert m['image'] > 0, 'zero response'
        return m

    res = S.calibrate(G, raw, DOMAIN, tab[P['reference_bits']]['e'], P['seeds'], render_metrics, P['signals'])
    save(out / 'results.json', res); shutil.rmtree(scratch, ignore_errors=True)


def design(ga, s):
    cal = ga.paths.outputs / 'gaussianavatars' / 'calibration'
    rs = {u: json.loads((cal / u / 'results.json').read_text()) for u in P['development'] + [s]}
    tab = {int(b): v for b, v in json.loads((cal / s / 'table.json').read_text()).items()}
    own, shared = S.own(rs[s], G, P['signals']), S.shared(rs, P['development'], G, P['signals'])
    des = {}
    for rate, (budget, base, ub) in P['rates'].items():
        ref = (base, A.uniform(G, ub) if ub else A.codec_heuristic(G))
        des[rate] = A.designs_at_budget(tab, CH, budget, own, shared, l1_table={b: tab[b]['l1'] for b in tab}, reference=ref)
    save(ga.paths.outputs / 'gaussianavatars' / 'designs' / f'{s}.json', dict(sens_id=own, sens_shared=shared, designs=des))


_LP = None


def lpips_seq(a, b):
    global _LP
    import torch, lpips
    if _LP is None:
        _LP = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    with torch.no_grad():
        return float(_LP(torch.from_numpy(a).float().cuda() * 2 - 1, torch.from_numpy(b).float().cuda() * 2 - 1).mean())


def evaluate(ga, s, rate, names, with_lpips=False, allocs=None, rdir=None):
    if allocs is None:
        des = json.loads((ga.paths.outputs / 'gaussianavatars' / 'designs' / f'{s}.json').read_text())['designs'][rate]
        allocs = {n: des[n] for n in (names or des)}
    rdir = rdir or ga.paths.outputs / 'gaussianavatars' / 'evaluation' / rate / s
    rdir.mkdir(parents=True, exist_ok=False); scratch = rdir / '_scratch'
    c = P['evaluation_controls']; cams = {y: ga.camera(s, y) for y in c['yaw_degrees']}
    teacher = {y: ga.sequence(ga.teacher(s), cam, c['anchor'], c['frames']) for y, cam in cams.items()}
    res, alias, uniq = {}, {}, {}
    for n, p in allocs.items():
        alias[n] = uniq.setdefault(json.dumps(p, sort_keys=True), n)
    for n in sorted(set(alias.values())):
        decp, nbytes = ga.encode(s, allocs[n], scratch / n)
        pred = {y: ga.sequence(decp, cam, c['anchor'], c['frames']) for y, cam in cams.items()}
        res[n] = dict(schedule=allocs[n], bytes=nbytes, **M.expression_score(pred, teacher))
        if with_lpips:
            res[n]['lpips'] = float(np.mean([lpips_seq(pred[y], teacher[y]) for y in cams]))
        shutil.rmtree(scratch / n); save(rdir / 'results.json', dict(res=res, alias=alias)); print('evaluated', s, rate, n, flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    return {n: res[alias[n]] for n in alias}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['calibrate', 'design', 'evaluate']); ap.add_argument('identities', nargs='+')
    ap.add_argument('--rate', default='b10', choices=list(P['rates'])); ap.add_argument('--designs', nargs='*'); ap.add_argument('--lpips', action='store_true')
    a = ap.parse_args(); ga = GaussianAvatars()
    for s in a.identities:
        {'calibrate': lambda: calibrate(ga, s), 'design': lambda: design(ga, s), 'evaluate': lambda: evaluate(ga, s, a.rate, a.designs, a.lpips)}[a.stage]()
