"""Fig. 3: (a) each design relative to uniform bits on three asset types; (b) share of the local-search improvement captured on three HRAvatar identities.

    python figures/fig3_allocation.py <collect dir> <results root> <out stem>
"""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
coll, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
data, h1 = f'{coll}/units.csv', f'{root}/allocation_headroom_h2_20261118/hravatar/analysis_oracle.json'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 0, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold'})
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1'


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
C = {'R': '#2a78d6', 'P': '#eb6834', 'S': '#1baf7a'}          # categorical slots 1-3, validated all-pairs (light)
ROWS = [('P_L1', 'Parameter fidelity:\nraw L1 (P$_{L1}$)', 'P', 'D'), ('P', 'Parameter fidelity:\nnormalized MSE (P)', 'P', 's'),
        ('S_sh', 'Captured-view image\nsensitivity (S)', 'S', 'o'), ('R_sh', 'ENCORE: response\nsensitivity (R)', 'R', 'o')]
ASSETS = [('HRAvatar', 'HRAvatar', 'relighting response', 'rates 144/176/208'), ('GaussianAvatars', 'GaussianAvatars', 'expression response', 'rates 472/590/708'),
          ('R3DG', 'Relightable scenes (R3DG)', 'relighting response', 'rates 528/660/792')]
v = defaultdict(dict)
for r in csv.DictReader(open(data)): v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4))
gs = fig.add_gridspec(1, 3, wspace=0.10, left=0.14, right=0.70, top=0.80, bottom=0.17); gsb = fig.add_gridspec(1, 1, left=0.80, right=0.985, top=0.80, bottom=0.17)
summary = {}
for ci, (a, title, ctrl, rates) in enumerate(ASSETS):
    ax = fig.add_subplot(gs[0, ci])
    for yi, (d, lab, fam, mk) in enumerate(ROWS):
        y = len(ROWS) - 1 - yi
        rat = np.array([e[d] / e['U'] for k, e in v.items() if k[0] == a and d in e])
        if not len(rat): ax.text(1.0, y, 'not run', ha='center', va='center', color=MUTED, fontsize=6); continue
        jit = np.random.default_rng(7 + yi).uniform(-0.18, 0.18, len(rat))
        ax.scatter(rat, y + jit, s=7, color=C[fam], alpha=0.35, linewidths=0, marker=mk, zorder=2)
        m = float(np.mean(rat)); summary[(a, d)] = dict(n=int(len(rat)), mean_ratio=m, mean_change=m - 1)
        units = sorted({k[1] for k in v if k[0] == a and d in v[k]})
        um = np.array([np.mean([v[k][d] / v[k]['U'] for k in v if k[0] == a and k[1] == u and d in v[k]]) for u in units])
        bs = np.random.default_rng(1711); bm = np.array([bs.choice(um, len(um)).mean() for _ in range(20000)]); cib = np.percentile(bm, [2.5, 97.5])
        summary[(a, d)]['ci_identity_level'] = cib.tolist()
        ax.plot(cib, [y, y], color=INK2, lw=1.0, zorder=3)
        ax.scatter([m], [y], s=46 if fam == 'R' else 34, color=C[fam], edgecolors='#fcfcfb', linewidths=1.0, marker=mk, zorder=4)
        ax.annotate(f'{(m - 1) * 100:+.0f}%'.replace('-', '−'), (m, y), xytext=(0, 10), textcoords='offset points', ha='center', va='bottom', fontsize=6.5, color=INK, fontweight='bold' if fam == 'R' else 'normal', zorder=6, bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    ax.set_xscale('log'); ax.set_xlim(0.02, 12); ax.set_ylim(-0.7, len(ROWS) - 0.35)
    ax.axvline(1, color=INK2, lw=0.8, zorder=1); ax.axvspan(1, 12, color='#f3f2ee', zorder=0, lw=0); better(ax, 'left')
    ax.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10])); ax.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1', '3', '10'])); ax.xaxis.set_minor_locator(NullLocator())
    for x in [0.1, 0.3, 3, 10]: ax.axvline(x, color=GRID, lw=0.5, zorder=0)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[1] for r in ROWS[::-1]] if ci == 0 else [])
    [t.set_fontweight('bold') for t in ax.get_yticklabels() if '(R)' in t.get_text()]
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=7.5, color=INK, loc='left', pad=20, fontweight='bold'); ax.text(0, 1.02, f'{ctrl}\n{rates}', transform=ax.transAxes, fontsize=6, color=INK2, va='bottom')
    if ci == 1: ax.set_xlabel('Response error relative to uniform bits at the same bit budget (log; 1 = uniform)', color=INK2)
    if ci == 0: ax.text(1.0, -0.62, 'uniform', ha='center', va='bottom', fontsize=6, color=INK2)
    if ci == 2: ax.text(1.15, -0.62, 'worse', ha='left', va='bottom', fontsize=6, color=MUTED)
fig.text(0.005, 0.95, 'a', fontsize=9, fontweight='bold', color=INK)
# b: headroom capture (HRAvatar, local oracle, 3 identities)
H = json.load(open(h1)); ids = [k for k in H if isinstance(H[k], dict) and 'final_judge' in H[k]]
axb = fig.add_subplot(gsb[0, 0]); BR = [('P', 'P', 's', True), ('S_sh', 'S', 'o', True), ('S_id', 'S', 'o', False), ('R_sh', 'R', 'o', True), ('R_id', 'R', 'o', False)]
for yi, (d, fam, mk, filled) in enumerate(BR):
    y = len(BR) - 1 - yi; c = np.array([H[s]['final_judge'][d]['captured'] for s in ids]) * 100; m = c.mean(); summary[('H1', d)] = dict(per_identity=c.tolist(), mean=float(m))
    axb.barh(y, m, height=0.55, color=C[fam] if filled else '#fcfcfb', edgecolor=C[fam], linewidth=1.0, zorder=2)
    axb.scatter(c, [y] * len(c), s=8, color=INK2, zorder=3, linewidths=0)
    axb.text(165, y, f'{m:.0f}%'.replace('-', '−'), va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold' if d in ('R_sh', 'R_id') else 'normal')
axb.axvline(0, color=INK2, lw=0.8); better(axb, 'right'); axb.axvline(100, color=MUTED, lw=0.6, ls=(0, (2, 2)))
axb.set_xlim(-125, 168); axb.set_ylim(-0.7, len(BR) - 0.35); axb.set_yticks(range(len(BR)))
axb.set_yticklabels(['R, own', 'R, shared', 'S, own', 'S, shared', 'P'][::1][::-1][::-1])
axb.set_yticklabels([b[0].replace('R_', 'ENCORE_').replace('_sh', ', shared').replace('_id', ', own') for b in BR][::-1]); axb.tick_params(axis='y', pad=2)
[t.set_fontweight('bold') for t in axb.get_yticklabels() if t.get_text().startswith('ENCORE')]
for s in ['top', 'right', 'left']: axb.spines[s].set_visible(False)
axb.set_xticks([-100, 0, 100]); axb.set_xlabel('Headroom captured (%)', color=INK2)
axb.set_title('Headroom (HRAvatar)', fontsize=7.5, color=INK, loc='left', pad=20, fontweight='bold'); axb.text(0, 1.02, 'local search = 100%\n3 identities', transform=axb.transAxes, fontsize=6, color=INK2, va='bottom')
fig.text(0.745, 0.95, 'b', fontsize=9, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
json.dump({f'{k[0]}|{k[1]}': x for k, x in summary.items()}, open(out + '_summary.json', 'w'), indent=1)
for k, x in summary.items(): print(k, x)
