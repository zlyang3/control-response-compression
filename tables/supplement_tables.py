"""Generate Supplementary LaTeX tables from stored results (read-only).

    python tables/supplement_tables.py <out dir> <results root> <collect dir>

Tables: per-unit response errors (3 assets, uniform-budget rates + default-rule rate), shared bit schedules, sensitivity
ratios, LPIPS means. <collect dir> is the output of analysis/collect.py."""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
OUTD, R, COLL = sys.argv[1], sys.argv[2], sys.argv[3]   # usage: supplement_tables.py <out dir> <results root> <collect dir>
os.makedirs(OUTD, exist_ok=True)
H2, H3, H4B = R + '/allocation_headroom_h2_20261118', R + '/rate_tiers_h3_20261118', R + '/r3dg_allocation_h4b_20261119'
def w(name, s): open(os.path.join(OUTD, name), 'w').write(s); print('wrote', name)
def esc(s): return s.replace('_', '\\_')
# ---------- per-unit response errors (from analysis/collect.py) ----------
v = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(COLL, 'units.csv'))): v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
for r in csv.DictReader(open(os.path.join(COLL, 'heuristic.csv'))): v[(r['asset'], r['unit'], 'H')][r['design']] = float(r['resp'])
RATES = {'HRAvatar': ['144', '176', '208', 'H'], 'GaussianAvatars': ['b8', 'b10', 'b12', 'H'], 'R3DG': ['b8', 'b10', 'b12', 'H']}
RLAB = {'H': 'heur.'}
COLS = ['U', 'P', 'P_L1', 'S_sh', 'R_sh', 'S_id', 'R_id']
CLAB = {'U': 'U', 'P': 'P', 'P_L1': 'P$_{\\mathrm{L1}}$', 'S_sh': 'S$_{\\mathrm{sh}}$', 'R_sh': 'R$_{\\mathrm{sh}}$', 'S_id': 'S$_{\\mathrm{id}}$', 'R_id': 'R$_{\\mathrm{id}}$'}
CTRL = {'HRAvatar': 'relighting', 'GaussianAvatars': 'expression', 'R3DG': 'relighting'}
for a, tag in [('HRAvatar', 'hr'), ('GaussianAvatars', 'ga'), ('R3DG', 'r3dg')]:
    units = sorted({k[1] for k in v if k[0] == a})
    lines = ['\\begin{table}[htbp]\\centering\\footnotesize',
             f'\\caption{{Per-unit {CTRL[a]}-response MAE ($\\times10^{{4}}$) on {esc(a) if a != "R3DG" else "R3DG scenes"}. Rows: identity or scene and rate (bits per Gaussian for HRAvatar; uniform depth for the others); ``heur.\'\' is the storage of the default rule, whose first column is the default rule H instead of U. Dashes: parameter-fidelity designs are not evaluated at that storage. Lowest value per row in bold.}}',
             f'\\label{{tab:units-{tag}}}', '\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{@{}llrrrrrrr@{}}', '\\toprule',
             'Unit & Rate & ' + ' & '.join('H/U' if c == 'U' else CLAB[c] for c in COLS) + '\\\\', '\\midrule']
    for u in units:
        for ri, t in enumerate(RATES[a]):
            e = v.get((a, u, t))
            if not e: continue
            vals = {c: (e.get('H') if (c == 'U' and t == 'H') else e.get(c)) for c in COLS}
            best = min(x for x in vals.values() if x is not None)
            cells = []
            for c in COLS:
                x = vals[c]
                if x is None: cells.append('--'); continue
                s = f'{x * 1e4:.3f}'; cells.append(f'\\textbf{{{s}}}' if abs(x - best) < 1e-15 else s)
            lines.append(f'{esc(u) if ri == 0 else ""} & {RLAB.get(t, t)} & ' + ' & '.join(cells) + '\\\\')
        lines.append('\\addlinespace[2pt]')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    w(f'units-{tag}.tex', '\n'.join(lines) + '\n')
# ---------- shared bit schedules ----------
def H3d(arm, s): return json.load(open(f'{H3}/{arm}/{s}/design.json'))['designs']
hr_ids = sorted(os.listdir(H3 + '/hravatar')); ga_ids = sorted(os.listdir(H3 + '/ga'))
rows = []
HG = ['xyz', 'rotation', 'scaling', 'opacity', 'albedo', 'roughness', 'reflectance']
GG = ['xyz', 'features_dc', 'features_rest', 'opacity', 'scaling', 'rotation']
def same(dl):
    out = {g: (min(d[g] for d in dl), max(d[g] for d in dl)) for g in dl[0]}
    out['_n'] = len({json.dumps(d, sort_keys=True) for d in dl}); return out
for t, lab in [('t144', '144'), ('t152', '152 (heur.)'), ('t208', '208')]:
    for n in ['S_sh', 'R_sh']: rows.append(('HRAvatar', lab, n, same([H3d('hravatar', s)[t][n] for s in hr_ids]), HG))
for n in ['S_sh', 'R_sh']: rows.append(('HRAvatar', '176', n, same([json.load(open(f'{H2}/hravatar/eval/{s}/design.json'))['designs'][n] for s in hr_ids]), HG))
for t, lab in [('b8', 'b8'), ('bH', 'bH (heur.)')]:
    for n in ['S_sh', 'R_sh']: rows.append(('GaussianAvatars', lab, n, same([H3d('ga', s)[t][n] for s in ga_ids]), GG))
for t in ['b10', 'b12']:
    for n in ['S_sh', 'R_sh']: rows.append(('GaussianAvatars', t, n, same([json.load(open(f'{H2}/ga/eval/{s}/design.json'))['designs'][f'{t}_{n}'] for s in ga_ids]), GG))
order = {'144': 0, '152 (heur.)': 1, '176': 2, '208': 3, 'b8': 0, 'bH (heur.)': 1, 'b10': 2, 'b12': 3}
rows.sort(key=lambda r: (r[0] != 'HRAvatar', order[r[1]], r[2]))
GL = {'xyz': 'pos.', 'rotation': 'rot.', 'scaling': 'scale', 'opacity': 'opac.', 'albedo': 'albedo', 'roughness': 'rough.', 'reflectance': 'refl.', 'features_dc': 'col.\\ DC', 'features_rest': 'col.\\ rest'}
lines = ['\\begin{table}[htbp]\\centering\\footnotesize', '\\caption{Shared bit schedules (bits per channel of each group), given as the range over the seven evaluation identities. Shared designs use the mean sensitivities of the development identities but each identity\'s own quantization-error table, so schedules can differ between identities; $k$ is the number of distinct schedules.}',
         '\\label{tab:schedules}', '\\setlength{\\tabcolsep}{3.5pt}']
for a, G in [('HRAvatar', HG), ('GaussianAvatars', GG)]:
    lines += [f'\\begin{{tabular}}{{@{{}}ll{"r" * len(G)}r@{{}}}}', '\\toprule', f'\\multicolumn{{{3 + len(G)}}}{{@{{}}l}}{{\\textbf{{{a}}}}}\\\\',
              'Rate & Design & ' + ' & '.join(GL[g] for g in G) + ' & $k$\\\\', '\\midrule']
    for r in rows:
        if r[0] == a: lines.append(f'{r[1]} & {CLAB[r[2]]} & ' + ' & '.join((str(r[3][g][0]) if r[3][g][0] == r[3][g][1] else f'{r[3][g][0]}--{r[3][g][1]}') for g in G) + f' & {r[3]["_n"]}' + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\par\\medskip']
lines += ['\\end{table}']
w('schedules.tex', '\n'.join(lines) + '\n')
# R3DG shared R design at b10 per scene (leave-one-scene-out) + incidents_dc/rest bits at all tiers
RG = ['xyz', 'normal', 'scaling', 'rotation', 'opacity', 'base_color', 'roughness', 'incidents_dc', 'incidents_rest']
RGL = {'xyz': 'pos.', 'normal': 'normal', 'scaling': 'scale', 'rotation': 'rot.', 'opacity': 'opac.', 'base_color': 'base', 'roughness': 'rough.', 'incidents_dc': 'ind.\\ DC', 'incidents_rest': 'ind.\\ rest'}
scenes = sorted(os.listdir(H4B + '/eval'))
lines = ['\\begin{table}[htbp]\\centering\\footnotesize', '\\caption{R3DG shared schedules at 660 bits (uniform 10) for the image (S$_{\\mathrm{sh}}$) and response (R$_{\\mathrm{sh}}$) designs. Shared designs are leave-one-scene-out and therefore differ between scenes.}',
         '\\label{tab:schedules-r3dg}', '\\setlength{\\tabcolsep}{3.5pt}', f'\\begin{{tabular}}{{@{{}}ll{"r" * len(RG)}@{{}}}}', '\\toprule', 'Scene & Design & ' + ' & '.join(RGL[g] for g in RG) + '\\\\', '\\midrule']
for s in scenes:
    d = json.load(open(f'{H4B}/eval/{s}/design.json'))['designs']['b10']
    for i, n in enumerate(['S_sh', 'R_sh']): lines.append(f'{esc(s) if i == 0 else ""} & {CLAB[n]} & ' + ' & '.join(str(d[n][g]) for g in RG) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
w('schedules-r3dg.tex', '\n'.join(lines) + '\n')
# ---------- sensitivity ratios ----------
hr = json.load(open(f'{H2}/hravatar/eval/{hr_ids[0]}/design.json'))['sens_shared']; ga = json.load(open(f'{H2}/ga/eval/{ga_ids[0]}/design.json'))['sens_shared']
lines = ['\\begin{table}[htbp]\\centering\\footnotesize', '\\caption{Shared response-to-image sensitivity ratios $s_g^{R}/s_g^{S}$ per group (development-identity means). Values above 1 mean the response signal weights the group more than the image signal.}',
         '\\label{tab:ratios}', '\\begin{tabular}{@{}lr@{\\qquad}lr@{}}', '\\toprule', '\\multicolumn{2}{@{}l}{HRAvatar (relighting)} & \\multicolumn{2}{l@{}}{GaussianAvatars (expression)}\\\\', '\\midrule']
hrr = sorted(((g, hr['R'][g] / hr['S'][g]) for g in HG), key=lambda x: x[1]); gar = sorted(((g, ga['R'][g] / ga['S'][g]) for g in GG), key=lambda x: x[1])
for i in range(max(len(hrr), len(gar))):
    l = f'{GL[hrr[i][0]]} & {hrr[i][1]:.2f}' if i < len(hrr) else ' & '; r = f'{GL[gar[i][0]]} & {gar[i][1]:.2f}' if i < len(gar) else ' & '
    lines.append(f'{l} & {r}\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
w('ratios.tex', '\n'.join(lines) + '\n')
r3 = {}
for s in scenes:
    g = json.load(open(f'{H4B}/sens/{s}/results.json'))['groups']; r3[s] = {k: g[k]['s']['R'] / g[k]['s']['S'] for k in RG}
lines = ['\\begin{table}[htbp]\\centering\\footnotesize', '\\caption{R3DG own response-to-image sensitivity ratios $s_g^{R}/s_g^{S}$ per scene (stored-tensor groups).}', '\\label{tab:ratios-r3dg}',
         '\\setlength{\\tabcolsep}{3.5pt}', f'\\begin{{tabular}}{{@{{}}l{"r" * len(RG)}@{{}}}}', '\\toprule', 'Scene & ' + ' & '.join(RGL[g] for g in RG) + '\\\\', '\\midrule']
for s in scenes: lines.append(f'{esc(s)} & ' + ' & '.join(f'{r3[s][g]:.2f}' for g in RG) + '\\\\')
lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
w('ratios-r3dg.tex', '\n'.join(lines) + '\n')
# ---------- LPIPS ----------
def lp_hr(path, n):
    j = json.load(open(path)); return j['res'][j['alias'][n]]['lpips']['lpips_relit']
def lp_ga(path, n):
    j = json.load(open(path)); return j['res'][j['alias'][n]]['lpips']
LP = defaultdict(dict)
for t, lab in [('t144', '144'), ('t176_lpips', '176'), ('t208', '208')]:
    for n in ['U', 'S_sh', 'R_sh']: LP['HRAvatar'][(lab, n)] = float(np.mean([lp_hr(f'{H3}/hravatar/{s}/{t}/results.json', n) for s in hr_ids]))
for t, lab in [('b8', 'b8'), ('b10_lpips', 'b10'), ('b12_lpips', 'b12')]:
    for n in ['U', 'S_sh', 'R_sh']: LP['GaussianAvatars'][(lab, n)] = float(np.mean([lp_ga(f'{H3}/ga/{s}/{t}/results.json', n) for s in ga_ids]))
for t in ['b8', 'b10', 'b12']:
    for n in ['U', 'S_sh', 'R_sh']: LP['R3DG'][(t, n)] = float(np.mean([json.load(open(f'{H4B}/eval/{s}/results.json'))[t][n]['lpips_relit'] for s in scenes]))
lines = ['\\begin{table}[p]\\centering\\footnotesize', '\\caption{\\textbf{Perceptual error follows response error.} Mean LPIPS (AlexNet; $\\times10^{3}$) of relit (HRAvatar, R3DG) or expression (GaussianAvatars) images relative to the uncompressed asset. R3DG uses the LPIPS implementation bundled with its code; absolute values are comparable only within an asset. Lower is better; bold marks the lowest value in each row.}',
         '\\label{tab:lpips}', '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrr@{}}', '\\toprule', 'Asset & Rate & U $\\downarrow$ & S$_{\\mathrm{sh}}$ $\\downarrow$ & R$_{\\mathrm{sh}}$ $\\downarrow$\\\\', '\\midrule']
for a in ['HRAvatar', 'GaussianAvatars', 'R3DG']:
    for i, t in enumerate(sorted({k[0] for k in LP[a]}, key=lambda x: int(''.join(c for c in x if c.isdigit())))):
        vals = [f'{LP[a][(t, n)] * 1e3:.3f}' for n in ['U', 'S_sh', 'R_sh']]; low = min(vals, key=float)
        lines.append(f'{a if i == 0 else ""} & {t} & ' + ' & '.join(f'\\textbf{{{v}}}' if v == low else v for v in vals) + '\\\\')
    lines.append('\\addlinespace[2pt]')
lines += ['\\bottomrule', '\\end{tabular*}', '\\end{table}']
w('lpips.tex', '\n'.join(lines) + '\n')
json.dump({a: {f'{k[0]}|{k[1]}': x for k, x in d.items()} for a, d in LP.items()}, open(os.path.join(OUTD, 'lpips_means.json'), 'w'), indent=1)
