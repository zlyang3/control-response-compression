"""Extended Data figure: FC-GS against GSCodec with uniform bits and with shared response allocation, on one HRAvatar
identity at the low and middle storage levels (renders from qualitative_fig_20261119/fcgs_<identity>, figures/selection/render_fcgs_example.py).
Usage: python ed_fcgs.py <out stem> <results root> [identity] [frame index] [light]"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

out, R = sys.argv[1], Path(sys.argv[2])
S = sys.argv[3] if len(sys.argv) > 3 else 'person_0000'; IDX = int(sys.argv[4]) if len(sys.argv) > 4 else 2; L = sys.argv[5] if len(sys.argv) > 5 else 'quadrangle_cloudy'
Q = R / 'qualitative_fig_20261119' / f'fcgs_{S}'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'pdf.fonttype': 42})
INK, INK2 = '#0b0b0b', '#52514e'
COLS = [('U', 'GSCodec, uniform bits', '#8a8984'), ('FCGS', 'FC-GS', '#0b0b0b'), ('R_sh', 'GSCodec + ENCORE (R)', '#2a78d6')]
z = np.load(Q / 'renders.npz'); meta = json.loads((Q / 'meta.json').read_text())
f = lambda k: z[k].astype(np.float64)
t0, t1 = f(f'teacher_cap_{IDX}'), f(f'teacher_{L}_{IDX}')
H, W = t0.shape[:2]; m = t0.sum(-1) > 0.03; ys, xs = np.nonzero(m)
cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; half = min(max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.06, H / 2, W / 2)
y0 = int(np.clip(cy - half, 0, H - 2 * half)); x0 = int(np.clip(cx - half, 0, W - 2 * half)); cr = (slice(y0, y0 + int(2 * half)), slice(x0, x0 + int(2 * half)))
LEVELS = [('low', '144 bits, 8-bit dynamics'), ('middle', '176 bits, 10-bit dynamics')]


def tag(ax, x, s, ha, bold=False, hi=False):
    ax.text(x, 0.035, s, transform=ax.transAxes, color='white', fontsize=6.2, ha=ha, va='bottom', fontweight='bold' if (bold or hi) else 'normal',
            bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.15', fc='#2a78d6' if hi else 'black', ec='none', alpha=0.9 if hi else 0.55))


fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4), facecolor='white')
left, top, bottom, gap, split, rgap = 0.115, 0.13, 0.04, 0.008, 0.03, 0.06
cw = (1 - left - 0.07 - 4 * gap - split) / 5; rh = (1 - top - bottom - rgap) / 2
summary = {}
for r, (lv, desc) in enumerate(LEVELS):
    E = {n: np.abs((f(f'{lv}_{n}_{L}_{IDX}') - f(f'{lv}_{n}_cap_{IDX}')) - (t1 - t0)).mean(-1) for n, _, _ in COLS}
    mae = {n: float(E[n].mean()) for n in E}; summary[lv] = mae
    vmax = np.percentile(np.concatenate([e.ravel() for e in E.values()]), 99.5); norm = LogNorm(vmin=vmax / 300, vmax=vmax)
    y = 1 - top - (r + 1) * rh - r * rgap
    for j in range(5):
        x = left + j * (cw + gap) + (split if j >= 2 else 0)
        ax = fig.add_axes([x, y, cw, rh]); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(False)
        if j < 2:
            ax.imshow(np.clip((t0, t1)[j][cr], 0, 1)); ax.text(0.5, -0.03, ('captured light', 'new light')[j], transform=ax.transAxes, ha='center', va='top', fontsize=5.8, color=INK2)
        else:
            n, title, col = COLS[j - 2]; im = ax.imshow(np.maximum(E[n][cr], vmax / 300), cmap='magma', norm=norm)
            tag(ax, 0.035, f'{mae[n] * 1e4:.2f}', 'left', True, hi=(n == 'R_sh'))
            mb = meta['bytes'][f'{lv}_{n}'] / 1e6; tag(ax, 0.965, f'{mb:.1f} MB', 'right')
            if r == 0: ax.set_title(title, fontsize=6.4, color=col, fontweight='bold', pad=3)
        if j == 0:
            ax.text(-0.08, 0.6, lv.capitalize() + '\nstorage', transform=ax.transAxes, ha='right', va='center', fontsize=6.6, fontweight='bold', color=INK)
            ax.text(-0.08, 0.3, desc.replace(', ', ',\n'), transform=ax.transAxes, ha='right', va='center', fontsize=5.4, color=INK2)
    cax = fig.add_axes([1 - 0.07 + 0.012, y + rh * 0.08, 0.008, rh * 0.84]); cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5, length=2, color=INK2, labelcolor=INK2); cb.outline.set_visible(False)
fig.text(left + cw + gap / 2, 0.985, 'Uncompressed avatar', ha='center', va='top', fontsize=7, fontweight='bold', color=INK)
fig.text(left + 2 * cw + 2 * gap + split + 1.5 * cw + gap, 0.985, 'Relighting-response error, |ΔÎ − ΔI| (log scale)', ha='center', va='top', fontsize=7, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=200)
print(json.dumps({k: {n: round(v * 1e4, 3) for n, v in d.items()} for k, d in summary.items()}))
