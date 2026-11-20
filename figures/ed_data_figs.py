"""Extended Data figures computed from stored results (no rendering).

    python figures/ed_data_figs.py <results root> <collected dir from analysis/collect.py> <out dir>

ed-rd.pdf         response error against storage for every design and asset (means over identities or scenes)
ed-yaw.pdf        response error relative to uniform bits at each camera yaw (avatars)
ed-sens.pdf       shared image and response sensitivity profiles over attribute groups
ed-schedules.pdf  bit depth per attribute group of each design at each rate (most common schedule over units)
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker
import matplotlib.pyplot as plt

R, COLL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic'})
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e6e5e1'


def better(ax, where='left', text='better'):
    """Grey cue for the favourable direction, inside the axes along the bottom edge."""
    kw = dict(transform=ax.transAxes, fontsize=6.3, color='#52514e', va='bottom', zorder=6)
    if where == 'left':
        ax.text(0.015, 0.02, '← ' + text, ha='left', **kw)
    elif where == 'right':
        ax.text(0.985, 0.02, text + ' →', ha='right', **kw)
    elif where == 'down-left':
        ax.annotate(text, xy=(0.04, 0.05), xytext=(0.17, 0.17), xycoords='axes fraction', textcoords='axes fraction', fontsize=6.3,
                    color='#52514e', ha='left', va='bottom', zorder=6, arrowprops=dict(arrowstyle='->', color='#52514e', lw=0.7))
C = {'U': '#8a8984', 'H': '#0b0b0b', 'P': '#eb6834', 'S_sh': '#1baf7a', 'R_sh': '#2a78d6'}
LAB = {'U': 'uniform bits', 'H': 'codec default rule', 'P': 'parameter fidelity (P)', 'S_sh': 'image-guided (S)', 'R_sh': 'response-guided (R)'}
ASSETS = [('HRAvatar', 'HRAvatar', 'relighting response'), ('GaussianAvatars', 'GaussianAvatars', 'expression response'),
          ('R3DG', 'Relightable scenes', 'relighting response')]
BUDGET = {'HRAvatar': {'144': 144, '176': 176, '208': 208}, 'GaussianAvatars': {'b8': 472, 'b10': 590, 'b12': 708},
          'R3DG': {'b8': 528, 'b10': 660, 'b12': 792}}
HBUD = {'HRAvatar': 152, 'GaussianAvatars': 496, 'R3DG': 552}
rd = lambda p: json.loads(Path(p).read_text())


def style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def letter(fig, x, y, s):
    fig.text(x, y, s, fontsize=9, fontweight='bold', color=INK, va='top')


# ---------------------------------------------------------------- rate-distortion
units = defaultdict(dict)
for r in csv.DictReader(open(COLL / 'units.csv')):
    units[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
heur = defaultdict(dict)
for r in csv.DictReader(open(COLL / 'heuristic.csv')):
    heur[(r['asset'], r['unit'])][r['design']] = float(r['resp'])
fig, axs = plt.subplots(1, 3, figsize=(183 / 25.4, 62 / 25.4)); fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.30, wspace=0.32)
for i, (a, name, ctrl) in enumerate(ASSETS):
    ax = axs[i]; style(ax)
    for d in ['U', 'P', 'S_sh', 'R_sh']:
        xs, ys = [], []
        for rate, b in BUDGET[a].items():
            v = [e[d] for (aa, u, rr), e in units.items() if aa == a and rr == rate and d in e]
            if v:
                xs.append(b); ys.append(np.mean(v) * 1e4)
        ax.plot(xs, ys, '-o', color=C[d], ms=3.2, lw=1.2, label=LAB[d], zorder=3)
    hv = [e['H'] for (aa, u), e in heur.items() if aa == a]
    ax.plot([HBUD[a]], [np.mean(hv) * 1e4], 's', color=C['H'], ms=4, label=LAB['H'], zorder=4)
    ax.set_yscale('log'); ax.set_xticks(list(BUDGET[a].values()) + [HBUD[a]]); better(ax, 'down-left')
    ax.tick_params(axis='x', labelsize=5.8); ax.grid(axis='y', color=GRID, lw=0.5, which='both'); ax.set_axisbelow(True)
    ax.set_xlabel('Bits per Gaussian', color=INK2); ax.set_ylabel(r'Response MAE ($\times10^{-4}$)' if i == 0 else '', color=INK2)
    ax.set_title(name, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
    ax.text(0, 1.03, f'{ctrl}, mean over {"7 identities" if a != "R3DG" else "8 scenes"}', transform=ax.transAxes, fontsize=6, color=INK2)
    letter(fig, 0.005 + i * 0.33, 0.97, 'abc'[i])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
fig.savefig(OUT / 'ed-rd.pdf'); plt.close(fig)

# ---------------------------------------------------------------- camera yaw
H2 = R / 'allocation_headroom_h2_20261118'
fig, axs = plt.subplots(1, 2, figsize=(120 / 25.4, 58 / 25.4)); fig.subplots_adjust(left=0.13, right=0.98, top=0.80, bottom=0.30, wspace=0.35)
yawset = {'HRAvatar': ['-10', '-5', '0', '5', '10'], 'GaussianAvatars': ['-1', '-0.5', '0', '0.5', '1']}
for i, a in enumerate(['HRAvatar', 'GaussianAvatars']):
    ax = axs[i]; style(ax); acc = defaultdict(list)
    if a == 'HRAvatar':
        for s in ['biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng']:
            Rj = rd(H2 / 'hravatar/eval' / s / 'judge/results.json'); al = Rj.get('_alias', {})
            get = lambda n: Rj[al.get(n, n)]['metrics']['per_yaw']
            for y in yawset[a]:
                for d in ['P', 'S_sh', 'R_sh']:
                    acc[(d, y)].append(get(d)[y]['relight_delta']['mae'] / get('U')[y]['relight_delta']['mae'])
    else:
        for s in ['nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng']:
            Rj = rd(H2 / 'ga/eval' / s / 'judge/results.json')
            get = lambda n: (Rj[Rj[n]['same_as']] if 'same_as' in Rj[n] else Rj[n])['per_yaw']
            for y in yawset[a]:
                for d in ['P', 'S_sh', 'R_sh']:
                    acc[(d, y)].append(get('b10_' + d)[y]['expression_delta'] / get('b10_U')[y]['expression_delta'])
    xs = [float(y) for y in yawset[a]]
    for d in ['P', 'S_sh', 'R_sh']:
        m = [np.mean(acc[(d, y)]) for y in yawset[a]]; lo = [np.min(acc[(d, y)]) for y in yawset[a]]; hi = [np.max(acc[(d, y)]) for y in yawset[a]]
        ax.fill_between(xs, lo, hi, color=C[d], alpha=0.12, lw=0); ax.plot(xs, m, '-o', color=C[d], ms=3, lw=1.2, label=LAB[d])
    ax.axhline(1, color=INK2, lw=0.8); ax.set_yscale('log'); ax.set_xticks(xs)
    ax.set_yticks([0.2, 0.5, 1, 2]); ax.set_yticklabels(['0.2', '0.5', '1', '2']); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Camera yaw (degrees)', color=INK2); ax.set_ylabel('Error / uniform bits (lower is better)' if i == 0 else '', color=INK2)
    ax.set_title(a, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
    ax.text(0, 1.03, '176 bits, relighting' if a == 'HRAvatar' else '590 bits, expression', transform=ax.transAxes, fontsize=6, color=INK2)
    letter(fig, 0.005 + i * 0.5, 0.97, 'ab'[i])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
fig.savefig(OUT / 'ed-yaw.pdf'); plt.close(fig)

# ---------------------------------------------------------------- sensitivity profiles
GLAB = {'xyz': 'position', 'rotation': 'rotation', 'scaling': 'scale', 'opacity': 'opacity', 'albedo': 'albedo', 'roughness': 'roughness',
        'reflectance': 'reflectance', 'features_dc': 'colour DC', 'features_rest': 'colour (higher)', 'normal': 'normal', 'base_color': 'base colour',
        'incidents_dc': 'indirect DC', 'incidents_rest': 'indirect (higher)'}
spec = [('HRAvatar', H2 / 'hravatar/sens', ['justin', 'nf_02', 'person_0004'], ['xyz', 'rotation', 'scaling', 'opacity', 'albedo', 'roughness', 'reflectance'], 'S', 'R'),
        ('GaussianAvatars', H2 / 'ga/sens', ['biden', 'justin', 'marcel'], ['xyz', 'features_dc', 'features_rest', 'opacity', 'scaling', 'rotation'], 'S', 'R'),
        ('Relightable scenes', R / 'r3dg_allocation_h4b_20261119/sens', ['hotdog', 'air_baloons', 'chair', 'jugs', 'lego', 'ficus', 'ship', 'drums'],
         ['xyz', 'normal', 'scaling', 'rotation', 'opacity', 'base_color', 'roughness', 'incidents_dc', 'incidents_rest'], 'S', 'R')]
fig, axs = plt.subplots(1, 3, figsize=(183 / 25.4, 64 / 25.4), gridspec_kw=dict(width_ratios=[7, 6, 9]))
fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.36, wspace=0.28)
for i, (name, folder, us, G, qs, qr) in enumerate(spec):
    ax = axs[i]; style(ax)
    res = {u: rd(folder / u / 'results.json')['groups'] for u in us}
    S = np.array([np.mean([res[u][g]['s'][qs] for u in us]) for g in G]); Rr = np.array([np.mean([res[u][g]['s'][qr] for u in us]) for g in G])
    S, Rr = S / S.sum(), Rr / Rr.sum(); x = np.arange(len(G))
    ax.bar(x - 0.19, S, 0.36, color=C['S_sh'], label='image sensitivity (S)'); ax.bar(x + 0.19, Rr, 0.36, color=C['R_sh'], label='response sensitivity (R)')
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels([GLAB[g] for g in G], rotation=40, ha='right', fontsize=5.8)
    ax.set_ylabel('Share of total sensitivity' if i == 0 else '', color=INK2); ax.grid(axis='y', color=GRID, lw=0.5, which='major'); ax.set_axisbelow(True)
    ax.set_title(name, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
    ax.text(0, 1.03, 'development identities (shared)' if i < 2 else 'mean over the eight scenes', transform=ax.transAxes, fontsize=6, color=INK2)
    letter(fig, 0.005 + [0, 0.33, 0.63][i], 0.97, 'abc'[i])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
fig.savefig(OUT / 'ed-sens.pdf'); plt.close(fig)

# ---------------------------------------------------------------- schedules
def mode(scheds, G):
    c = Counter(json.dumps([s[g] for g in G]) for s in scheds); return json.loads(c.most_common(1)[0][0]), len(c)


rows_spec = []
HG = spec[0][3]; GG = spec[1][3]; RG = spec[2][3]
hr_rates = [('t144', 144, 'U'), ('t152', 152, 'H'), ('t176', 176, 'U'), ('t208', 208, 'U')]
ga_rates = [('b8', 472, 'U'), ('bH', 496, 'H'), ('b10', 590, 'U'), ('b12', 708, 'U')]
r3_rates = [('b8', 528, 'U'), ('bH', 552, 'H'), ('b10', 660, 'U'), ('b12', 792, 'U')]


def hr_designs(rate):
    out = defaultdict(list)
    for s in ['biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng']:
        d = rd(H2 / 'hravatar/eval' / s / 'design.json')['designs'] if rate == 't176' else rd(R / 'rate_tiers_h3_20261118/hravatar' / s / 'design.json')['designs'][rate]
        for n, p in d.items():
            out[n].append(p)
    return out


def ga_designs(rate):
    out = defaultdict(list)
    for s in ['nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng']:
        if rate in ('b10', 'b12'):
            d = {k[len(rate) + 1:]: v for k, v in rd(H2 / 'ga/eval' / s / 'design.json')['designs'].items() if k.startswith(rate + '_')}
        else:
            d = rd(R / 'rate_tiers_h3_20261118/ga' / s / 'design.json')['designs'][rate]
        for n, p in d.items():
            out[n].append(p)
    return out


def r3_designs(rate):
    out = defaultdict(list)
    for s in ['hotdog', 'air_baloons', 'chair', 'jugs', 'lego', 'ficus', 'ship', 'drums']:
        for n, p in rd(R / 'r3dg_allocation_h4b_20261119/eval' / s / 'design.json')['designs'][rate].items():
            out[n].append(p)
    return out


fig = plt.figure(figsize=(183 / 25.4, 150 / 25.4))
blocks = [('HRAvatar', HG, hr_rates, hr_designs), ('GaussianAvatars', GG, ga_rates, ga_designs), ('Relightable scenes', RG, r3_rates, r3_designs)]
xs0 = [0.10, 0.43, 0.75]; widths = [0.27, 0.25, 0.24]
for bi, (name, G, rates, getter) in enumerate(blocks):
    rows, labels = [], []
    for rate, budget, base in rates:
        d = getter(rate)
        for n in [base, 'P', 'S_sh', 'R_sh']:
            m, k = mode(d[n], G); rows.append(m); labels.append(f'{budget}  {"U" if n == "U" else "H" if n == "H" else n.replace("_sh", "")}' + ('' if k == 1 else f' ({k})'))
    M = np.array(rows, float)
    ax = fig.add_axes([xs0[bi], 0.10, widths[bi], 0.80])
    ax.imshow(M, cmap='Blues', vmin=4, vmax=17, aspect='auto')
    for (r, c), v in np.ndenumerate(M):
        ax.text(c, r, f'{int(v)}', ha='center', va='center', fontsize=5.6, color='white' if v >= 12 else INK)
    for r in range(4, len(rows), 4):
        ax.axhline(r - 0.5, color='white', lw=2.5)
    ax.set_xticks(range(len(G))); ax.set_xticklabels([GLAB[g] for g in G], rotation=50, ha='right', fontsize=5.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=5.6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(name, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=6)
    letter(fig, xs0[bi] - 0.085, 0.95, 'abc'[bi])
fig.savefig(OUT / 'ed-schedules.pdf'); plt.close(fig)
print('written', sorted(p.name for p in OUT.glob('ed-*.pdf')))
