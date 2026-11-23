"""Extended Data table of the FC-GS checkpoint comparison on the development identities (label tab:lambda).

    python tables/fcgs_checkpoint.py <out dir> <results root>

Means over the three HRAvatar development identities of storage and errors for each native FC-GS checkpoint, with
12-bit material and dynamic attributes (experiments/fcgs.py sweep). The lowest error in each column is set in bold.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc.protocol import HRAVATAR  # noqa: E402

OUTD, R = Path(sys.argv[1]), Path(sys.argv[2]); OUTD.mkdir(parents=True, exist_ok=True)
D = R / 'hr_fcgs_native_development_20261112'
LAMBDAS = ['0.0001', '0.0002', '0.0004', '0.0008']
KEYS = ['captured', 'relight_image', 'expression_delta', 'relight_delta']
res = {s: json.loads((D / s / 'results.json').read_text()) for s in HRAVATAR['development']}
mb = {l: np.mean([res[s][l]['natural_bytes'] for s in res]) / 1e6 for l in LAMBDAS}
err = {(l, k): 1e3 * np.mean([res[s][l]['metrics'][k] for s in res]) for l in LAMBDAS for k in KEYS}
best = {k: min(err[(l, k)] for l in LAMBDAS) for k in KEYS}
cell = lambda l, k: (f'\\textbf{{{err[(l, k)]:.5f}}}' if err[(l, k)] == best[k] else f'{err[(l, k)]:.5f}')
lines = [r'\begin{table}[htbp]', r'\centering',
         r'\caption{Native FC-GS checkpoint comparison on three development identities with 12-bit material and dynamic attributes. '
         r'Errors are MAE multiplied by $10^3$; storage is in decimal MB. Bold values mark the lowest errors.}',
         r'\label{tab:lambda}', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}rrrrrr@{}}', r'\toprule',
         r'$\lambda$ & MB & \shortstack{Captured\\image} & \shortstack{Relit\\image} & \shortstack{Expression\\response} & \shortstack{Relighting\\response}\\',
         r'\midrule']
lines += [f'{l} & {mb[l]:.3f} & ' + ' & '.join(cell(l, k) for k in KEYS) + r'\\' for l in LAMBDAS]
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(OUTD / 'lambda-table.tex').write_text('\n'.join(lines) + '\n'); print('wrote lambda-table.tex')
