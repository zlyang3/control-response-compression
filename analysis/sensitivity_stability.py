"""Cross-identity stability of captured-view image (S) and response (R) sensitivities, from the stored calibrations (Supplementary Table S10).

    python analysis/sensitivity_stability.py <results root> <out.json>

1) spread of log10 relative sensitivities (s_g / geometric mean over groups) across 10 identities
2) leave-one-out transfer: allocation designed from the other 9 identities' mean sensitivity, scored by the held-out identity's own predicted objective
   (sum_g s_own,g * e_own,g(b_g)) relative to its own optimum. Evaluated on the 7 evaluation identities (tables exist only there).
"""
import json, sys
from pathlib import Path
import numpy as np
B = Path(sys.argv[1]) / 'allocation_headroom_h2_20261118'; OUT = Path(sys.argv[2])
ARMS = {
    'hravatar': dict(root=B / 'hravatar', sig={'S': 'S', 'R': 'R'},
                     ids=['justin', 'nf_02', 'person_0004', 'biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng'],
                     ev=['biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng'],
                     ch={'xyz': 3, 'rotation': 4, 'scaling': 3, 'opacity': 1, 'albedo': 3, 'roughness': 1, 'reflectance': 1}, budgets={'176': 176}),
    'ga': dict(root=B / 'ga', sig={'S': 'S', 'R': 'R'},
               ids=['biden', 'justin', 'marcel', 'nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng'],
               ev=['nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng'],
               ch={'xyz': 3, 'features_dc': 3, 'features_rest': 45, 'opacity': 1, 'scaling': 3, 'rotation': 4}, budgets={'b10': 590, 'b12': 708}),
}
BITS = list(range(6, 17))


def dp(cost, ch, budget):
    best = {0: (0.0, {})}
    for g in ch:
        nxt = {}
        for used, (c0, a) in best.items():
            for b in BITS:
                u = used + ch[g] * b
                if u > budget: continue
                c = c0 + cost[g][b]
                if u not in nxt or c < nxt[u][0]: nxt[u] = (c, {**a, g: b})
        best = nxt
    return best[budget][1]


rep = {}
for arm, A in ARMS.items():
    G = list(A['ch']); sens = {s: json.loads((A['root'] / 'sens' / s / 'results.json').read_text())['groups'] for s in A['ids']}
    out = {}
    for q in A['sig']:
        M = np.log10(np.array([[sens[s][g]['s'][q] for g in G] for s in A['ids']]))
        rel = M - M.mean(1, keepdims=True)                      # log relative sensitivity per identity
        sd = rel.std(0, ddof=1)
        out[q] = dict(sd_log10_relative={g: float(x) for g, x in zip(G, sd)}, mean_sd=float(sd.mean()),
                      median_pairwise_spearman=float(np.median([np.corrcoef(np.argsort(np.argsort(rel[i])), np.argsort(np.argsort(rel[j])))[0, 1]
                                                               for i in range(len(rel)) for j in range(i + 1, len(rel))])))
        # leave-one-out transfer (predicted objective under the held-out identity's own sensitivities)
        loo = {}
        for bname, budget in A['budgets'].items():
            regs = []; same = 0
            for s in A['ev']:
                tab = {int(b): v['e'] for b, v in json.loads((A['root'] / 'eval' / s / 'design.json').read_text())['table'].items()}
                own = {g: sens[s][g]['s'][q] for g in G}
                others = [t for t in A['ids'] if t != s]
                shared = {g: float(np.mean([sens[t][g]["s"][q] for t in others])) for g in G}  # arithmetic mean, as in the frozen shared design
                f = lambda pol: sum(own[g] * tab[pol[g]][g] for g in G)
                p_own = dp({g: {b: own[g] * tab[b][g] for b in BITS} for g in G}, A['ch'], budget)
                p_tr = dp({g: {b: shared[g] * tab[b][g] for b in BITS} for g in G}, A['ch'], budget)
                regs.append(f(p_tr) / f(p_own) - 1); same += p_tr == p_own
            loo[bname] = dict(mean_predicted_regret=float(np.mean(regs)), max=float(np.max(regs)), identical=f'{same}/{len(A["ev"])}')
        out[q]['loo_transfer'] = loo
    rep[arm] = out
    print(f'== {arm}')
    for q in A['sig']:
        o = out[q]; print(f' {q}: mean sd(log10 rel) {o["mean_sd"]:.3f}  median pairwise Spearman {o["median_pairwise_spearman"]:.3f}')
        print('    per group sd:', ' '.join(f'{g}={v:.3f}' for g, v in o['sd_log10_relative'].items()))
        print('    LOO transfer:', json.dumps(o['loo_transfer']))
OUT.write_text(json.dumps(rep, indent=1))
