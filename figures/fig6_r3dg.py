"""Fig. 6 (relightable scenes): (a) response error against bits per Gaussian for each design, with the codec's default
rule at its own budget; (b) every scene's response error under ENCORE relative to uniform bits. The grouping variant and
the re-traced visibility check are in Supplementary Fig. S1 (figures/supp_fig1_r3dg.py).

    python figures/fig6_r3dg.py <collect dir> <out stem>
"""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
coll, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans'})
INK, INK2, MUTED, GRID, SH = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1', '#f3f2ee'
C = {'R': '#2a78d6', 'S': '#1baf7a', 'P': '#eb6834', 'U': '#8a8984', 'H': '#0b0b0b'}
MINUS = '−'
BITS = {'b8': 528, 'b10': 660, 'b12': 792}

u = defaultdict(dict)
for r in csv.DictReader(open(f'{coll}/units.csv')):
    if r['asset'] == 'R3DG': u[(r['unit'], r['rate'])][r['design']] = float(r['resp'])
h = defaultdict(dict)
for r in csv.DictReader(open(f'{coll}/heuristic.csv')):
    if r['asset'] == 'R3DG': h[r['unit']][r['design']] = float(r['resp'])
q = defaultdict(dict)
for r in csv.DictReader(open(f'{coll}/r3dg.csv')): q[(r['set'], r['unit'], r['tier'])][r['design']] = float(r['resp'])
scenes = sorted({k[0] for k in u})
stats = {}

fig = plt.figure(figsize=(183 / 25.4, 66 / 25.4))
G = [fig.add_gridspec(1, 1, left=l, right=r, top=0.76, bottom=0.2) for l, r in [(0.075, 0.44), (0.62, 0.90)]]

# a: rate-distortion over the eight scenes
ax = fig.add_subplot(G[0][0, 0])
LINES = [('U', 'uniform bits', C['U'], '-', 1.1), ('P', 'parameter fidelity (P)', C['P'], '-', 1.1), ('S_sh', 'image-guided (S)', C['S'], (0, (3, 1.5)), 1.1),
         ('R_sh', 'ENCORE (R)', C['R'], '-', 1.8)]
for d, lab, col, ls, lw in LINES:
    ys = [1e4 * np.mean([u[(s, t)][d] for s in scenes]) for t in BITS]; stats[f'a|{d}'] = ys
    ax.plot(list(BITS.values()), ys, color=col, ls=ls, lw=lw, zorder=3 + (d == 'R_sh'))
    ax.scatter(list(BITS.values()), ys, s=16 if d != 'R_sh' else 22, color=col, edgecolors='#fcfcfb', linewidths=0.7, zorder=4 + (d == 'R_sh'))
hH = 1e4 * np.mean([h[s]['H'] for s in scenes]); hR = 1e4 * np.mean([h[s]['R_sh'] for s in scenes]); stats['a|H'] = hH; stats['a|R_sh@H'] = hR
ax.scatter([552], [hH], s=26, marker='s', color=C['H'], zorder=5); ax.scatter([552], [hR], s=22, color=C['R'], edgecolors='#fcfcfb', linewidths=0.7, zorder=5)
ax.annotate('', xy=(552, hR * 1.08), xytext=(552, hH * 0.92), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.7, mutation_scale=6))
ax.text(552, hR / 1.8, f'{MINUS}{(1 - np.mean([h[s]["R_sh"] / h[s]["H"] for s in scenes])) * 100:.0f}% vs\ndefault rule',
        fontsize=5.8, color=INK, va='top', ha='center', fontweight='bold', linespacing=1.1, zorder=8,
        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))
red = 1 - np.mean([np.mean([u[(s, t)]['R_sh'] / u[(s, t)]['U'] for t in BITS]) for s in scenes]); stats['a|R_vs_U'] = red
top = 1.6 * max(max(stats[f'a|{d}']) for d, *_ in LINES)
ax.set_yscale('log'); ax.set_xlim(500, 815); ax.set_ylim(0.012, top)
ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100])); ax.yaxis.set_major_formatter(FixedFormatter(['0.1', '1', '10', '100'])); ax.yaxis.set_minor_locator(NullLocator())
ax.set_xticks([528, 660, 792]); ax.set_xlabel('Bits per Gaussian', color=INK2); ax.set_ylabel('Response error (×10$^{-4}$, log)', color=INK2)
for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
for y in [0.1, 1, 10]: ax.axhline(y, color=GRID, lw=0.5, zorder=0)
ax.set_title(f'ENCORE: {MINUS}{red * 100:.0f}% vs uniform bits', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
hd = [Line2D([], [], color=c, ls=ls, lw=lw, marker='o', ms=3.5, mfc=c, mec='#fcfcfb') for _, _, c, ls, lw in LINES] + [Line2D([], [], ls='none', marker='s', ms=4, color=C['H'])]
leg = ax.legend(hd, [l for _, l, _, _, _ in LINES] + ['default rule'], loc='lower left', frameon=False, fontsize=5.6, handlelength=2.0, borderaxespad=0.2, labelspacing=0.3)
[t.set_fontweight('bold') for t in leg.get_texts() if 'ENCORE' in t.get_text()]
fig.text(0.005, 0.93, 'a', fontsize=9, fontweight='bold', color=INK)

# b: every scene
bx = fig.add_subplot(G[1][0, 0])
per = {s: [u[(s, t)]['R_sh'] / u[(s, t)]['U'] for t in BITS] for s in scenes}
order = sorted(scenes, key=lambda s: np.mean(per[s]))
for yi, s in enumerate(order):
    y = len(order) - 1 - yi; r = per[s]; m = np.mean(r); stats[f'b|{s}'] = dict(per_rate=r, mean=m)
    bx.plot([min(r), max(r)], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
    bx.scatter(r, [y] * 3, s=8, color=C['R'], alpha=0.45, linewidths=0, zorder=2)
    bx.scatter([m], [y], s=30, color=C['R'], edgecolors='#fcfcfb', linewidths=0.8, zorder=3)
    bx.text(3.3, y, f'{MINUS}{(1 - m) * 100:.0f}%', va='center', ha='right', fontsize=6.3, color=INK, fontweight='bold')
    bx.text(-0.02, y, s.replace('_', ' '), va='center', ha='right', fontsize=6.2, color=INK, transform=bx.get_yaxis_transform())
bx.set_xscale('log'); bx.set_xlim(0.015, 3.4); bx.set_ylim(-0.7, len(order) - 0.3); bx.axvline(1, color=INK2, lw=0.8)
bx.text(1, 1.01, 'uniform', ha='center', va='bottom', fontsize=5.6, color=INK2, transform=bx.get_xaxis_transform())
bx.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); bx.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1'])); bx.xaxis.set_minor_locator(NullLocator())
for x in [0.03, 0.1, 0.3]: bx.axvline(x, color=GRID, lw=0.5, zorder=0)
bx.set_yticks([]); [bx.spines[s_].set_visible(False) for s_ in ['top', 'right', 'left']]
bx.set_xlabel('ENCORE / uniform bits (log)', color=INK2)
bx.set_title('Every scene improves', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
bx.text(0.015, 0.02, '← better', transform=bx.transAxes, fontsize=6.3, color=INK2, va='bottom')
fig.text(0.53, 0.93, 'b', fontsize=9, fontweight='bold', color=INK)

fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in stats.items() if k.startswith(('a|R_vs', 'a|H', 'a|R_sh@'))}, default=float))
