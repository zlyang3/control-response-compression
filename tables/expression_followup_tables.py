"""Supplementary tables of the expression follow-ups (Supplementary Section S4): HRAvatar expression-response design
against the image design per rate, and the GaussianAvatars geometry swap.

    python tables/expression_followup_tables.py <out dir> <expression_followup.json>

Writes <out dir>/expression-followup.tex (both tables).
"""
import json
import sys
from pathlib import Path

out, src = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
out.mkdir(parents=True, exist_ok=True)
BS = chr(92)


def num(x):
    v = 100 * x
    t = '0.0' if abs(v) < 0.05 else f'{v:+.1f}'
    return t.replace('-', '$-$').replace('+', '$+$')


def cell(d, bold=False):
    lo, hi = d['ci']
    m = num(d['mean']) + BS + '%'
    if bold:
        m = BS + 'textbf{' + m + '}'
    return f'{m} [{num(lo)}, {num(hi)}]'


h = src['hravatar_expression']
L = ['\\begin{table}[htbp]', '\\centering',
     '\\caption{\\textbf{Expression on relightable avatars: the expression-response design against image guidance over the same frames.} '
     'Change in expression-response error of the HRAvatar design calibrated on the expression response (R$_\\mathrm{X}$) relative to the '
     'captured-view image design (S), which already averages image error over the same calibration frames; seven evaluation identities, '
     f"95\\% bootstrap intervals over identities; negative values favour R$_\\mathrm{{X}}$. S re-rendered at 144 and 208 bits matched its stored result in all {h['n_checks']} units.}}",
     '\\label{tab:hr-expression}', '\\small', '\\begin{tabular}{@{}lrr@{}}', '\\toprule',
     'Rate (bits per Gaussian) & Shared sensitivities & Own sensitivities\\\\', '\\midrule']
for r, lab in [('t144', '144'), ('t176', '176'), ('t208', '208')]:
    d = h['per_rate'][r]
    L.append(f"{lab} & {cell(d['Rx_sh_vs_S_sh'])} & {cell(d['Rx_id_vs_S_id'])}\\\\")
L.append(f"Pooled over rates & {cell(h['pooled']['Rx_sh_vs_S_sh|expr'], True)} & {cell(h['pooled']['Rx_id_vs_S_id|expr'], True)}\\\\")
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']

g = src['ga_geometry_swap']
V = [('S+dc', 'S $+$ DC colour'), ('S+rot', 'S $+$ rotation'), ('S+xyz', 'S $+$ position'),
     ('S+geo', 'S $+$ four geometric groups'), ('R-rot', 'R $-$ rotation')]
L += ['\\begin{table}[htbp]', '\\centering',
      '\\caption{\\textbf{Geometry swap on expression-driven avatars.} Starting from the shared image (S) and response (R) designs of '
      'GaussianAvatars, groups are set to the other design\'s bit depth. S $+$ rotation, S $+$ position and S $+$ four geometric groups '
      '(position, rotation, scale and opacity) raise those groups of S to R\'s depths; S $+$ DC colour spends the extra bits of '
      'S $+$ rotation on DC colour instead; R $-$ rotation lowers the rotation of R to S\'s depth, and for it the gap columns give the '
      'share of the gap that stays closed. Extra bits per Gaussian relative to the starting design '
      '(range over the six identities whose designs differ; in the seventh, S and R differ by at most one bit); share of the gap between '
      'S and R closed at each rate, on the mean error over identities; and change in expression-response error relative to R, pooled over '
      f"rates (95\\% bootstrap intervals over seven identities). S re-rendered matched its stored result in all {g['n_checks']} units. "
      'At 708 bits DC colour reaches its 16-bit limit, so S$+$DC adds 9 instead of 12 bits for some identities.}',
      '\\label{tab:geometry-swap}', '\\small', '\\begin{tabular}{@{}lrrrrr@{}}', '\\toprule',
      ' & & \\multicolumn{3}{c}{Gap closed} & \\\\', '\\cmidrule(lr){3-5}',
      'Design & Extra bits & 472 & 590 & 708 & Relative to R\\\\', '\\midrule']
eb = g['extra_bits_per_gaussian']
for v, lab in V:
    vals = [x[v] for k, x in eb.items() if not k.endswith('/yufeng')]
    rng = f'{min(vals):+d}' if min(vals) == max(vals) else f'{min(vals):+d} to {max(vals):+d}'
    rng = rng.replace('-', '$-$').replace('+', '$+$')
    gc = ' & '.join(f"{100 * g['gap_closed'][r][v]:.0f}\\%" for r in ['b8', 'b10', 'b12'])
    L.append(f"{lab} & {rng} & {gc} & {cell(g['pooled_vs_R'][v], v == 'S+geo')}\\\\")
L.append(f"S (image design) & -- & 0\\% & 0\\% & 0\\% & {cell(g['pooled_vs_R']['S'])}\\\\")
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
(out / 'expression-followup.tex').write_text('\n'.join(L))
print('wrote', out / 'expression-followup.tex')
