"""Extended Data Fig. 1: examples on identities and scenes not shown in the main figures, in the layout of Fig. 2.
Usage: python ed_fig1_examples.py <out stem> <results root>"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
out, RESULTS = sys.argv[1], sys.argv[2]   # usage: fig2_examples.py <out stem> <results root>
Q = Path(RESULTS) / 'qualitative_fig_20261119'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'pdf.fonttype': 42})
INK, INK2 = '#0b0b0b', '#52514e'
C = {'R_sh': '#2a78d6', 'S_sh': '#1baf7a', 'P': '#eb6834', 'U': '#8a8984'}
NAMES = ['U', 'P', 'S_sh', 'R_sh']
TITLE = {'U': 'Uniform bits', 'P': 'Parameter fidelity (P)', 'S_sh': 'Image-guided (S)', 'R_sh': 'ENCORE (R)'}
MINUS = '−'
# (directory, row label, rate, key of source control, key of changed control, view index or None, source label, changed label)
ROWS = [('hr2_person_0000', 'HRAvatar\nperson_0000', 176, 'cap_0', 'quadrangle_cloudy_0', None, 'captured light', 'new light'),
        ('hr2_yufeng', 'HRAvatar\nyufeng', 176, 'cap_1', 'quadrangle_cloudy_1', None, 'captured light', 'new light'),
        ('ga_person_0004', 'Gaussian-\nAvatars\nperson_0004', 590, 'f0', 'f4', None, 'anchor expression', 'new expression'),
        ('ga_person_0000', 'Gaussian-\nAvatars\nperson_0000', 590, 'f0', 'f4', None, 'anchor expression', 'new expression'),
        ('r3dg_chair', 'Relightable\nscene\nchair', 660, 'original', 'env6', 3, 'learned light', 'new light'),
        ('r3dg_lego', 'Relightable\nscene\nlego', 660, 'original', 'env12', 1, 'learned light', 'new light')]


def load(d, k0, k1, v):
    z = np.load(Q / d / 'renders.npz'); a = {}
    for n in ['teacher'] + NAMES:
        x0, x1 = z[f'{n}_{k0}'].astype(np.float64), z[f'{n}_{k1}'].astype(np.float64)
        if v is not None: x0, x1 = x0[v], x1[v]
        a[n] = (x0, x1)
    return a


def crop_of(t0, bgval):
    H, W = t0.shape[:2]; m = np.abs(t0 - bgval).sum(-1) > 0.03; ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.06
    half = min(half, H / 2, W / 2); y0 = int(np.clip(cy - half, 0, H - 2 * half)); x0 = int(np.clip(cx - half, 0, W - 2 * half)); s = int(2 * half)
    return slice(y0, y0 + s), slice(x0, x0 + s)


def tag(ax, x, y, s, ha, bold=False, hi=False):
    ax.text(x, y, s, transform=ax.transAxes, color='white', fontsize=6.2, ha=ha, va='bottom', fontweight='bold' if (bold or hi) else 'normal',
            bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.15', fc=C['R_sh'] if hi else 'black', ec='none', alpha=0.9 if hi else 0.55))


FW, FH = 183 / 25.4, 190 / 25.4
fig = plt.figure(figsize=(FW, FH), facecolor='white')
left, right, top, bottom = 0.105, 0.075, 0.05, 0.02
gap, rgap, split = 0.006, 0.02, 0.022
cw = (1 - left - right - 5 * gap - split) / 6
rh = (1 - top - bottom - 5 * rgap) / 6
summary = {}
for r, (d, name, rate, k0, k1, v, c0lab, c1lab) in enumerate(ROWS):
    a = load(d, k0, k1, v); t0, t1 = a['teacher']
    cr = crop_of(t0, t0[2, 2])
    E = {n: np.abs((a[n][1] - a[n][0]) - (t1 - t0)).mean(-1) for n in NAMES}
    mae = {n: float(E[n].mean()) for n in NAMES}; summary[f'{d}_{r}'] = dict(mae=mae, control=[k0, k1, v], rate=rate)
    vmax = np.percentile(np.concatenate([E[n].ravel() for n in NAMES]), 99.5); norm = LogNorm(vmin=vmax / 300, vmax=vmax)
    y = 1 - top - (r + 1) * rh - r * rgap
    disp = (lambda x: np.clip(x, 0, 1) ** (1 / 2.2)) if d.startswith('r3dg') else (lambda x: np.clip(x, 0, 1))
    for j in range(6):
        x = left + j * (cw + gap) + (split if j >= 2 else 0)
        ax = fig.add_axes([x, y, cw, rh]); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(False)
        if j < 2:
            ax.imshow(disp((t0, t1)[j][cr]), interpolation='lanczos')
            ax.text(0.5, -0.03, (c0lab, c1lab)[j], transform=ax.transAxes, ha='center', va='top', fontsize=5.8, color=INK2)
        else:
            n = NAMES[j - 2]; im = ax.imshow(np.maximum(E[n][cr], vmax / 300), cmap='magma', norm=norm, interpolation='lanczos')
            tag(ax, 0.035, 0.035, f'{mae[n] * 1e4:.2f}', 'left', bold=True)
            if n != 'U':
                dd = (mae[n] / mae['U'] - 1) * 100; tag(ax, 0.965, 0.035, f'{dd:+.0f}%'.replace('-', MINUS), 'right', hi=(n == 'R_sh'))
            if r == 0: ax.set_title(TITLE[n], fontsize=6.6, color=C[n], fontweight='bold', pad=3)
        if j == 0:
            ax.text(-0.08, 0.58, name, transform=ax.transAxes, ha='right', va='center', fontsize=6.6, fontweight='bold', color=INK, linespacing=1.15)
            ax.text(-0.08, 0.33, f'{rate} bits', transform=ax.transAxes, ha='right', va='center', fontsize=5.8, color=INK2)
    cax = fig.add_axes([1 - right + 0.012, y + rh * 0.08, 0.008, rh * 0.84]); cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5, length=2, color=INK2, labelcolor=INK2); cb.outline.set_visible(False)
ty = 1 - 0.018
fig.text(left + cw + gap / 2, ty, 'Uncompressed asset', ha='center', va='top', fontsize=7, fontweight='bold', color=INK)
fig.text(left + 2 * cw + 2 * gap + split + 2 * cw + 1.5 * gap, ty, 'Response error at the same bit budget, |ΔÎ − ΔI| (log scale)',
         ha='center', va='top', fontsize=7, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=220)
json.dump(summary, open(out + '_summary.json', 'w'), indent=1)
print(json.dumps({k: {n: round(x * 1e4, 3) for n, x in s['mae'].items()} for k, s in summary.items()}))
