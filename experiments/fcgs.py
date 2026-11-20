"""FC-GS as an external reference on HRAvatar (Fig. 5a,b; Supplementary Section S11).

    python experiments/fcgs.py encode   <identities...> [--lambda 0.0001]   FC-GS geometry bitstream (FC-GS environment via CRC_FCGS_PYTHON)
    python experiments/fcgs.py evaluate <identities...> --level low|middle|high [--lambda 0.0001]
    python experiments/fcgs.py sweep    justin nf_02 person_0004            checkpoint comparison on development identities (12-bit sidecars)

FC-GS codes the 3DGS geometry; material and dynamic attributes are coded with uniform bits (8 / 10 / 12 at the low /
middle / high levels), permuted into FC-GS's decoder order. One checkpoint (lambda) is used at every level; it was
chosen on the development identities (`sweep`). Outputs under <outputs>/fcgs/.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc import metrics as M  # noqa: E402
from crc.assets.hravatar import complete_packet, dynamic_packet, fcgs_packet  # noqa: E402
from crc.assets.hravatar.backend import HRAvatar, EPOCH  # noqa: E402
from crc.protocol import HRAVATAR as P  # noqa: E402

LEVEL_BITS = {'low': 8, 'middle': 10, 'high': 12}
SWEEP = ['0.0001', '0.0002', '0.0004', '0.0008']


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, indent=1))


def bitstream(hr, s, lmd, encode_if_missing=True) -> Path:
    root = hr.paths.outputs / 'fcgs' / f'lambda_{lmd}' / s
    bits = root / 'bits' / lmd / '0'
    if not (bits / fcgs_packet.ORDER_NAME).exists():
        if not encode_if_missing:
            raise FileNotFoundError(bits)
        fcgs_packet.prepare_input(hr.teacher(s) / f'saved_model/epoch_{EPOCH}/point_cloud.ply', root / 'input.ply')
        fcgs_packet.encode_geometry(root / 'input.ply', root / 'bits', lmd)
    return bits


def build(hr, s, bits_dir, nbits, lmd, base: Path) -> int:
    """Complete packet with FC-GS geometry and `nbits` uniform material and dynamic attributes; returns its size."""
    ex = hr.export(s); order = bits_dir / fcgs_packet.ORDER_NAME
    fcgs_packet.reorder_dynamic(ex / 'dynamic_attrs_raw.npz', order, base / 'dynamic_reordered.npz', tuple(dynamic_packet.QUANTIZABLE_DYNAMIC_KEYS))
    dynamic_packet.write_packet(base / 'dynamic_reordered.npz', base / 'dynamic', mode='int', bits=nbits)
    fcgs_packet.write_packet(ex / 'gaussians_geometry.npz', ex / 'material_attrs_raw.npz', bits_dir, order, base / 'static', nbits, lmd)
    complete_packet.build_packet(ex, base / 'dynamic', hr.teacher(s), base / 'complete', static_packet_dir=base / 'static', include_rate_padding=True)
    return complete_packet.packet_summary(base / 'complete')['packet_bytes']


def evaluate(hr, s, level, lmd, spec=None, out=None, bits_dir=None):
    spec = spec or P['evaluation_controls']
    out = out or hr.paths.outputs / 'fcgs' / f'lambda_{lmd}' / s / level
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    bits_dir = bits_dir or bitstream(hr, s, lmd)
    nbytes = build(hr, s, bits_dir, LEVEL_BITS[level], lmd, out / 'packet')
    runtime, d = hr.decode(out / 'packet')
    t = hr.read_model(hr.teacher(s))
    tdir = hr.render(s, hr.teacher(s), out / 'teacher', spec, t['opacity'])
    pdir = hr.render(s, runtime, out / 'fcgs', spec, d['opacity'])
    res = dict(identity=s, level=level, lambda_value=lmd, material_bits=LEVEL_BITS[level], dynamic_bits=LEVEL_BITS[level],
               natural_bytes=nbytes, metrics=M.hravatar_multiview(tdir, pdir, spec))
    save(out / 'results.json', res); shutil.rmtree(tdir); shutil.rmtree(pdir)
    return res


def sweep(hr, s):
    spec = dict(P['evaluation_controls'], yaw_degrees=[0])
    rows = {}
    for lmd in SWEEP:
        try:
            r = evaluate(hr, s, 'high', lmd, spec=spec, out=hr.paths.outputs / 'fcgs' / 'sweep' / s / lmd)
            rows[lmd] = dict(natural_bytes=r['natural_bytes'], **{k: r['metrics']['per_yaw']['0'][k]['mae'] for k in ['captured', 'expression_delta', 'relight_image', 'relight_delta']})
        except Exception as e:   # a checkpoint that fails to encode or decode is reported and excluded
            rows[lmd] = dict(failed=repr(e))
        save(hr.paths.outputs / 'fcgs' / 'sweep' / s / 'results.json', rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['encode', 'evaluate', 'sweep']); ap.add_argument('identities', nargs='+')
    ap.add_argument('--level', default='middle', choices=list(LEVEL_BITS)); ap.add_argument('--lambda', dest='lmd', default='0.0001')
    a = ap.parse_args(); hr = HRAvatar(); fcgs_packet.configure(hr.paths.third_party)
    for s in a.identities:
        if a.stage == 'encode':
            bitstream(hr, s, a.lmd)
        elif a.stage == 'evaluate':
            evaluate(hr, s, a.level, a.lmd)
        else:
            sweep(hr, s)
