"""Filesystem locations, read from a YAML/JSON file or environment variables.

Copy configs/paths.example.json to configs/paths.json (or set CRC_PATHS=/path/to/file.json) and fill in:

  third_party  : folder holding the pinned upstream repositories (HRAvatar, GaussianAvatars, GSCodec_Studio, FCGS,
                 Relightable3DGaussian); see third_party/README.md
  data         : prepared inputs (INSTA sequences in each avatar format, Synthetic4Relight, NeRF-Synthetic, HDR maps)
  teachers     : trained uncompressed assets (one folder per identity or scene)
  outputs      : where experiments write their results

Individual entries can be overridden with environment variables CRC_THIRD_PARTY, CRC_DATA, CRC_TEACHERS, CRC_OUTPUTS.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEYS = ('third_party', 'data', 'teachers', 'outputs')


@dataclass(frozen=True)
class Paths:
    third_party: Path
    data: Path
    teachers: Path
    outputs: Path

    def out(self, *parts) -> Path:
        p = self.outputs.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def load(path: str | os.PathLike | None = None) -> Paths:
    path = Path(path or os.environ.get('CRC_PATHS', REPO / 'configs' / 'paths.json'))
    cfg = json.loads(path.read_text()) if path.exists() else {}
    vals = {}
    for k in KEYS:
        v = os.environ.get('CRC_' + k.upper(), cfg.get(k))
        if v is None:
            raise KeyError(f'path "{k}" not set: add it to {path} or set CRC_{k.upper()}')
        vals[k] = Path(v).expanduser()
    return Paths(**vals)
