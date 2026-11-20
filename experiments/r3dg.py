"""Relightable-scene experiments (R3DG; relighting response).

    python experiments/r3dg.py calibrate <scenes...> [--grouping stored|merged]   visibility trace, error tables, sensitivities
    python experiments/r3dg.py design    [--grouping ...]                           designs for all scenes (leave-one-scene-out shared)
    python experiments/r3dg.py evaluate  <scenes...> [--grouping ...] [--lpips]    all rates, teacher visibility kept fixed
    python experiments/r3dg.py retrace   <scenes...> [--grouping merged]           visibility re-traced from decoded geometry (Fig. 6c)

Run in the R3DG environment. Outputs under <outputs>/r3dg_<grouping>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import allocation as A, config, metrics as M, sensitivity as S  # noqa: E402
from crc.codecs import gscodec  # noqa: E402
from crc.domains import R3DGDomain  # noqa: E402
from crc.protocol import R3DG as P  # noqa: E402

DOMAIN = R3DGDomain()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=1))


def groups(grouping):
    return (P['groups'], P['channels']) if grouping == 'stored' else (P['merged_groups'], P['merged_channels'])


def calibrate(out_root, s, grouping):
    import torch
    from crc.assets.r3dg.backend import R3DGScene
    out = out_root / 'calibration' / s; out.mkdir(parents=True, exist_ok=False)
    sc = R3DGScene(s, grouping); t = sc.teacher; G, _ = groups(grouping)
    vis = sc.trace(); torch.save(vis, out / 'teacher_visibility.pt')
    tab = {}
    for b in range(6, 17):
        e, par, l1 = {}, {}, {}
        for g in G:
            d = gscodec.quantize_dequantize(sc.upstream, g, t[g], b)
            e[g] = DOMAIN.err(g, d, t[g]); par[g] = DOMAIN.pnorm(g, d, t[g]); l1[g] = float(np.abs(d.astype(np.float64) - t[g]).sum())
        tab[b] = dict(e=e, param=par, l1=l1)
    save(out / 'table.json', {str(b): v for b, v in tab.items()})
    sc.set_visibility(vis); teach = {k: v.astype(np.float64) for k, v in sc.render(P['calibration']).items()}

    def render_metrics(g, vals):
        sc.write({**t, g: vals}); sc.set_visibility(vis)
        m = M.relighting_score(sc.render(P['calibration']), teach, list(P['calibration']['lights']))
        assert m['image_original'] > 0 or m['relight_delta'] > 0, 'zero response'
        return m

    res = S.calibrate(G, t, DOMAIN, tab[P['reference_bits']]['e'], P['seeds'], render_metrics, P['signals'])
    sc.write(t); save(out / 'results.json', res)


def design(out_root, grouping):
    G, CH = groups(grouping); scenes = list(P['scenes']); cal = out_root / 'calibration'
    rs = {s: json.loads((cal / s / 'results.json').read_text()) for s in scenes}
    for s in scenes:
        tab = {int(b): v for b, v in json.loads((cal / s / 'table.json').read_text()).items()}
        own, shared = S.own(rs[s], G, 'SR'), S.shared(rs, [x for x in scenes if x != s], G, 'SR')
        des = {}
        for tier, (budget, base, ub) in P['rates'].items():
            ref = (base, A.uniform(G, ub) if ub else A.codec_heuristic(G))
            des[tier] = A.designs_at_budget(tab, CH, budget, own, shared, l1_table={b: tab[b]['l1'] for b in tab}, reference=ref, groups=G)
        save(out_root / 'designs' / f'{s}.json', dict(sens_id=own, sens_shared=shared, designs=des))


def lpips_relit(pred, teacher):
    import torch
    from lpipsPyTorch.modules.lpips import LPIPS   # LPIPS (AlexNet) bundled with R3DG
    global _LP
    if '_LP' not in globals():
        _LP = LPIPS('alex', '0.1').cuda().eval()
    v = []
    with torch.no_grad():
        for k in P['evaluation_controls']['lights']:
            a = torch.from_numpy(teacher[k]).float().cuda() * 2 - 1; b = torch.from_numpy(pred[k]).float().cuda() * 2 - 1
            for i in range(a.shape[0]):
                v.append(float(_LP(a[i:i + 1].clamp(-1, 1), b[i:i + 1].clamp(-1, 1))))
    return float(np.mean(v))


def evaluate(out_root, s, grouping, with_lpips, tiers=None, names=None):
    import torch
    from crc.assets.r3dg.backend import R3DGScene
    des = json.loads((out_root / 'designs' / f'{s}.json').read_text())['designs']
    sc = R3DGScene(s, grouping); vis = torch.load(out_root / 'calibration' / s / 'teacher_visibility.pt'); sc.set_visibility(vis)
    spec = P['evaluation_controls']; teach_raw = sc.render(spec); teach = {k: v.astype(np.float64) for k, v in teach_raw.items()}
    res, cache = {}, {}
    for tier in tiers or des:
        res[tier] = {}
        for n in names or des[tier]:
            pol = des[tier][n]; key = json.dumps(pol, sort_keys=True)
            if key not in cache:
                sc.write(sc.quantized(pol)); sc.set_visibility(vis); pred = sc.render(spec)
                cache[key] = dict(policy=pol, metrics=M.relighting_score(pred, teach, list(spec['lights'])))
                if with_lpips:
                    cache[key]['lpips_relit'] = lpips_relit(pred, teach_raw)
            res[tier][n] = cache[key]; save(out_root / 'evaluation' / s / 'results.json', res); print('evaluated', s, tier, n, flush=True)
    sc.write(sc.teacher)
    return res


def retrace(out_root, s, grouping, repeats):
    import torch
    from crc.assets.r3dg.backend import R3DGScene
    des = json.loads((out_root / 'designs' / f'{s}.json').read_text())['designs'][P['retrace']['rate']]
    sc = R3DGScene(s, grouping); t = sc.teacher; sc.set_visibility(torch.load(out_root / 'calibration' / s / 'teacher_visibility.pt'))
    spec = P['evaluation_controls']; L = list(spec['lights'])
    teach = {k: v.astype(np.float64) for k, v in sc.render(spec).items()}
    res = {'teacher_retrace': []}; out = out_root / 'retrace' / s
    for _ in range(repeats):
        sc.write(t); sc.trace(); res['teacher_retrace'].append(M.relighting_score(sc.render(spec), teach, L)); save(out / 'results.json', res)
    for n in ['U', 'S_sh', 'R_sh']:
        res[n] = []
        for _ in range(repeats):
            sc.write(sc.quantized(des[n])); sc.trace(); res[n].append(M.relighting_score(sc.render(spec), teach, L)); save(out / 'results.json', res)
    sc.write(t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['calibrate', 'design', 'evaluate', 'retrace']); ap.add_argument('scenes', nargs='*')
    ap.add_argument('--grouping', default='stored', choices=['stored', 'merged']); ap.add_argument('--lpips', action='store_true')
    ap.add_argument('--repeats', type=int, default=P['retrace']['repeats'])
    a = ap.parse_args(); out_root = config.load().out(f'r3dg_{a.grouping}')
    if a.stage == 'design':
        design(out_root, a.grouping)
    for s in a.scenes:
        {'calibrate': lambda: calibrate(out_root, s, a.grouping), 'evaluate': lambda: evaluate(out_root, s, a.grouping, a.lpips),
         'retrace': lambda: retrace(out_root, s, a.grouping, a.repeats), 'design': lambda: None}[a.stage]()
