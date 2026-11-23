"""Export the results archive distributed with the code (results/) from the full experiment outputs.

    python tools/export_results.py <experiment outputs> <out dir>

Copies the JSON files listed in results/MANIFEST.txt (the files that reproduce.sh reads), keeping their relative paths.
Absolute paths of the machine the experiments ran on (packet, runtime and teacher locations) are replaced by
'<not distributed>/<file name>'; no script reads them. Renders, packets, checkpoints and visibility tensors are not
part of the archive.
"""
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
manifest = Path(__file__).resolve().parents[1] / 'results' / 'MANIFEST.txt'
files = [l.strip() for l in manifest.read_text().splitlines() if l.strip() and not l.startswith('#')]


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, str) and x.startswith(('/media/', '/home/', '/mnt/', '/tmp/')):
        return '<not distributed>/' + Path(x).name
    return x


n = 0
for rel in files:
    dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(scrub(json.loads((src / rel).read_text())), indent=1) + '\n'); n += 1
print(f'exported {n} files to {out}')
