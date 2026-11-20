"""Prefilter the six HDR environment maps used for HRAvatar relighting (cmft radiance + irradiance), with hash checks.

    python preprocessing/hravatar_envmaps.py --cmft <cmftRelease> --hdr-dir <folder with the 2k .hdr files> --out-root <data>/hravatar_envmaps

The HDRs are Poly Haven assets (CC0); download URLs and SHA-256 hashes are in hravatar_envmaps_assets.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / "hravatar_envmaps_assets.json"
HDR_DIR = Path(".")
EXPECTED_SPECULAR = [
    "specular_0_1024x512.tga",
    "specular_1_512x256.tga",
    "specular_2_256x128.tga",
    "specular_3_128x64.tga",
    "specular_4_64x32.tga",
    "specular_5_32x16.tga",
    "specular_6_16x8.tga",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmft", type=Path, required=True)
    parser.add_argument("--hdr-dir", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: dict[str, Any]) -> str:
    body = dict(payload)
    body.pop("sha256", None)
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def radiance_command(cmft: Path, source: Path, out_dir: Path, threads: int) -> list[str]:
    return [
        str(cmft),
        "--input", str(source),
        "--filter", "radiance",
        "--srcFaceSize", "256",
        "--excludeBase", "false",
        "--mipCount", "7",
        "--generateMipChain", "false",
        "--glossScale", "10",
        "--glossBias", "3",
        "--lightingModel", "blinnbrdf",
        "--edgeFixup", "none",
        "--dstFaceSize", "256",
        "--numCpuProcessingThreads", str(threads),
        "--useOpenCL", "false",
        "--inputGammaNumerator", "1.0",
        "--inputGammaDenominator", "1.0",
        "--outputGammaNumerator", "1.0",
        "--outputGammaDenominator", "1.0",
        "--outputNum", "1",
        "--output0", str(out_dir / "specular"),
        "--output0params", "tga,bgr8,latlong",
    ]


def irradiance_command(cmft: Path, source: Path, out_dir: Path, threads: int) -> list[str]:
    return [
        str(cmft),
        "--input", str(source),
        "--filter", "irradiance",
        "--srcFaceSize", "256",
        "--dstFaceSize", "128",
        "--numCpuProcessingThreads", str(threads),
        "--inputGammaNumerator", "1.0",
        "--inputGammaDenominator", "1.0",
        "--outputGammaNumerator", "1.0",
        "--outputGammaDenominator", "1.0",
        "--outputNum", "1",
        "--output0", str(out_dir / "diffuse"),
        "--output0params", "tga,bgr8,latlong",
    ]


def prepare_light(light: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    asset_id = str(light["asset_id"])
    source = HDR_DIR / str(light["source_path"])
    if not source.is_file():
        raise FileNotFoundError(source)
    source_hash = sha256_file(source)
    if source_hash != light["source_sha256"]:
        raise ValueError(f"Frozen source hash mismatch for {asset_id}")

    out_dir = args.out_root / asset_id
    copied_hdr = out_dir / f"{asset_id}.hdr"
    radiance = radiance_command(args.cmft, copied_hdr, out_dir, args.threads)
    irradiance = irradiance_command(args.cmft, copied_hdr, out_dir, args.threads)
    if not args.check_only:
        if out_dir.exists():
            if not args.overwrite:
                raise FileExistsError(out_dir)
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        shutil.copy2(source, copied_hdr)
        run(radiance)
        run(irradiance)

    expected = [copied_hdr, out_dir / "diffuse.tga", *(out_dir / name for name in EXPECTED_SPECULAR)]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CMFT outputs for {asset_id}: {missing}")
    files = [
        {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in expected
    ]
    return {
        "asset_id": asset_id,
        "stratum": light["stratum"],
        "role": light["role"],
        "source_path": str(source.resolve()),
        "source_sha256": source_hash,
        "out_dir": str(out_dir.resolve()),
        "radiance_command": radiance,
        "irradiance_command": irradiance,
        "files": files,
        "ready": True,
    }


def main() -> None:
    args = parse_args()
    global HDR_DIR
    HDR_DIR = args.hdr_dir
    if args.manifest is None:
        args.manifest = args.out_root / "manifest.json"
    freeze = load_json(args.freeze)
    if freeze.get("schema") != "rsce-static-hdr-asset-freeze-v1":
        raise ValueError("Unexpected freeze schema")
    if freeze.get("status") != "frozen_unrendered":
        raise ValueError(f"Unexpected freeze status: {freeze.get('status')}")
    if freeze.get("avatar_rendering_performed") is not False:
        raise ValueError("Asset freeze is not marked unrendered")
    if len(freeze.get("lights", [])) != 6:
        raise ValueError("Expected exactly six frozen lights")
    if not args.cmft.is_file():
        raise FileNotFoundError(args.cmft)
    if args.manifest.exists() and not args.overwrite and not args.check_only:
        raise FileExistsError(args.manifest)

    rows = [prepare_light(light, args) for light in freeze["lights"]]
    payload = {
        "schema": "rsce-static-hdr-cmft-manifest-v1",
        "status": "ready_unrendered",
        "freeze_manifest": str(args.freeze.resolve()),
        "freeze_manifest_sha256": sha256_file(args.freeze),
        "freeze_canonical_sha256": freeze["sha256"],
        "cmft_binary": str(args.cmft.resolve()),
        "cmft_binary_sha256": sha256_file(args.cmft),
        "threads": args.threads,
        "rows": rows,
        "ready": all(row["ready"] for row in rows),
        "avatar_rendering_performed": False,
    }
    payload["sha256"] = canonical_hash(payload)
    write_json_atomic(args.manifest, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "lights": len(rows),
                "files": sum(len(row["files"]) for row in rows),
                "sha256": payload["sha256"],
                "out": str(args.manifest),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
