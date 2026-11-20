"""HRAvatar complete packet: GSCodec static attributes, quantized dynamic attributes, decoder configuration and
optional zero padding to a common storage size. Decoding rebuilds a model folder that HRAvatar loads unchanged."""

from __future__ import annotations


import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .codec_io import load_attributes, read_ply_geometry, resolve_saved_model_dir
from .dynamic_packet import METADATA_NAME as DYNAMIC_METADATA_NAME
from .dynamic_packet import PAYLOAD_NAME as DYNAMIC_PAYLOAD_NAME
from .dynamic_packet import packet_summary as dynamic_packet_summary
from .dynamic_packet import read_packet as read_dynamic_packet
from .repack import reconstruct_f_dc_from_raw_albedo, write_geometry_ply
from crc.codecs import gscodec
from . import fcgs_packet

GSCODEC_PTQ_SCHEMA = gscodec.SCHEMA
DATA_PREFIXES: dict[str, str] = {}   # set by crc.assets.hravatar.backend: original data prefix -> local data folder


def _gscodec_summary(packet_dir, metadata=None):
    s = gscodec.static_packet_summary(packet_dir)
    meta = metadata if metadata is not None else gscodec.read_static_packet(packet_dir)[2]
    s['source_active_bytes'] = sum(int(r['rows']) * int(r['channels']) * 4 for r in meta['records'])
    return s


SCHEMA = "hravatar-complete-packet-v1"
MANIFEST_NAME = "manifest.json"
PADDING_NAME = "rate_padding.bin"
STATIC_FILES = {
    "geometry": "gaussians_geometry.npz",
    "material": "material_attrs_raw.npz",
    "lighting": "lighting_attrs_raw.npz",
}
STATIC_DISPATCH = {
    GSCODEC_PTQ_SCHEMA: {
        "files": (gscodec.METADATA,),
        "packet_files": lambda d: [d / gscodec.METADATA, d / gscodec.PAYLOAD],
        "read": gscodec.read_static_packet,
        "summary": _gscodec_summary,
    },
    fcgs_packet.SCHEMA: {   # FC-GS geometry + uniform material attributes (external-codec comparison)
        "files": (fcgs_packet.METADATA_NAME,),
        "packet_files": fcgs_packet.packet_files,
        "read": fcgs_packet.read_packet,
        "summary": fcgs_packet.packet_summary,
    },
}


def static_packet_schema(packet_dir: Path) -> str:
    matches = [
        schema
        for schema, dispatch in STATIC_DISPATCH.items()
        if all((packet_dir / name).is_file() for name in dispatch["files"])
    ]
    if GSCODEC_PTQ_SCHEMA in matches:
        try:
            metadata = load_json(packet_dir / gscodec.METADATA)
        except (OSError, ValueError, json.JSONDecodeError):
            matches.remove(GSCODEC_PTQ_SCHEMA)
        else:
            if metadata.get("schema") != GSCODEC_PTQ_SCHEMA:
                matches.remove(GSCODEC_PTQ_SCHEMA)
    if len(matches) != 1:
        raise ValueError(f"Static packet schema is missing or ambiguous: {matches}")
    return matches[0]


def static_packet_files(packet_dir: Path, schema: str) -> list[Path]:
    dispatch = STATIC_DISPATCH[schema]
    resolver = dispatch.get("packet_files")
    if resolver is not None:
        return list(resolver(packet_dir))
    return [packet_dir / name for name in dispatch["files"]]


def read_dispatched_static_packet(packet_dir: Path, expected_schema: str | None = None):
    schema = static_packet_schema(packet_dir)
    if expected_schema is not None and schema != expected_schema:
        raise ValueError(f"Static packet schema mismatch: manifest={expected_schema}, files={schema}")
    dispatch = STATIC_DISPATCH.get(schema)
    if dispatch is None:
        raise ValueError(f"Unsupported static packet schema: {schema}")
    return dispatch["read"](packet_dir)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_zero_file_atomic(path: Path, size: int) -> None:
    if size < 0:
        raise ValueError("Padding size cannot be negative")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    block = b"\0" * min(size, 1 << 20)
    remaining = size
    with tmp.open("wb") as stream:
        while remaining:
            chunk = block if remaining >= len(block) else b"\0" * remaining
            stream.write(chunk)
            remaining -= len(chunk)
    os.replace(tmp, path)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def prepare_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        shutil.rmtree(path)
    path.mkdir(parents=True)


def copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def file_record(path: Path, packet_dir: Path, role: str) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(packet_dir)),
        "role": role,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def packet_files(packet_dir: Path) -> list[Path]:
    return sorted(path for path in packet_dir.rglob("*") if path.is_file())


def packet_summary(packet_dir: Path) -> dict[str, Any]:
    manifest = read_manifest(packet_dir)
    files = packet_files(packet_dir)
    component_bytes = sum(path.stat().st_size for path in files if path.name != MANIFEST_NAME)
    manifest_bytes = (packet_dir / MANIFEST_NAME).stat().st_size
    padding_bytes = sum(
        int(item["bytes"])
        for item in manifest["components"]
        if item["role"] == "transmitted_rate_padding"
    )
    packet_bytes = component_bytes + manifest_bytes
    return {
        "schema": SCHEMA,
        "dynamic": manifest["dynamic"],
        "static": manifest.get("static"),
        "component_bytes": component_bytes,
        "manifest_bytes": manifest_bytes,
        "packet_bytes": packet_bytes,
        "used_packet_bytes": packet_bytes - padding_bytes,
        "padding_bytes": padding_bytes,
        "padding_fraction": padding_bytes / packet_bytes if packet_bytes else 0.0,
        "file_count": len(files),
    }


def build_packet(
    export_dir: Path,
    dynamic_packet_dir: Path,
    source_model: Path,
    packet_dir: Path,
    overwrite: bool = False,
    static_packet_dir: Path | None = None,
    include_rate_padding: bool = False,
) -> dict[str, Any]:
    export_metadata = load_json(export_dir / "metadata.json")
    source_saved = resolve_saved_model_dir(source_model)
    cfg_args = source_model / "cfg_args"
    if not cfg_args.exists():
        raise FileNotFoundError(cfg_args)

    # Fully decode packets once before admitting them to the complete packet.
    _, dynamic_metadata = read_dynamic_packet(dynamic_packet_dir)
    static_summary: dict[str, Any] | None = None
    static_schema: str | None = None
    if static_packet_dir is not None:
        static_schema = static_packet_schema(static_packet_dir)
        static_dispatch = STATIC_DISPATCH[static_schema]
        _, _, static_metadata = static_dispatch["read"](static_packet_dir)
        full_static_summary = static_dispatch["summary"](static_packet_dir, static_metadata)
        static_summary = {
            "schema": static_schema,
            "source_active_bytes": full_static_summary["source_active_bytes"],
            "payload_bytes": full_static_summary["payload_bytes"],
            "metadata_bytes": full_static_summary["metadata_bytes"],
            "packet_bytes": full_static_summary["packet_bytes"],
        }
    prepare_dir(packet_dir, overwrite)

    records: list[dict[str, Any]] = []
    raw_roles = ("lighting",) if static_packet_dir is not None else tuple(STATIC_FILES)
    for role in raw_roles:
        name = STATIC_FILES[role]
        src = export_dir / name
        if not src.exists():
            if role == "lighting":
                continue
            raise FileNotFoundError(src)
        dst = packet_dir / "components" / name
        copy_or_link(src, dst)
        records.append(file_record(dst, packet_dir, f"transmitted_{role}"))

    if static_packet_dir is not None:
        for src in static_packet_files(static_packet_dir, static_summary["schema"]):
            name = src.name
            dst = packet_dir / "static" / name
            copy_or_link(src, dst)
            records.append(file_record(dst, packet_dir, "transmitted_static"))

    network_rel = (export_metadata.get("files") or {}).get("network")
    if network_rel:
        src = export_dir / network_rel
        dst = packet_dir / "components" / "flame_params_net.pth"
        copy_or_link(src, dst)
        records.append(file_record(dst, packet_dir, "transmitted_network"))

    cfg_dst = packet_dir / "decoder" / "cfg_args"
    copy_or_link(cfg_args, cfg_dst)
    records.append(file_record(cfg_dst, packet_dir, "transmitted_decoder_config"))

    for name in (DYNAMIC_PAYLOAD_NAME, DYNAMIC_METADATA_NAME):
        src = dynamic_packet_dir / name
        dst = packet_dir / "dynamic" / name
        copy_or_link(src, dst)
        records.append(file_record(dst, packet_dir, "transmitted_dynamic"))

    if include_rate_padding:
        padding_path = packet_dir / "rate" / PADDING_NAME
        write_zero_file_atomic(padding_path, 0)
        records.append(file_record(padding_path, packet_dir, "transmitted_rate_padding"))

    scalar_attrs = export_metadata.get("attribute_metadata") or {}
    expected_scalars = {"min_roughness", "max_roughness", "min_reflectance", "max_reflectance"}
    if set(scalar_attrs) != expected_scalars:
        raise ValueError(f"Unexpected scalar attribute contract: {sorted(scalar_attrs)}")

    manifest = {
        "schema": SCHEMA,
        "version": 1,
        "decoder": {
            "target": "HRAvatar GaussianHeadModel.load_model",
            "cfg_args": "decoder/cfg_args",
            "external_render_input": "camera and FLAME control sequence referenced by source_path",
        },
        "components": records,
        "attribute_scalars": scalar_attrs,
        "dynamic": dynamic_packet_summary(dynamic_packet_dir, dynamic_metadata),
        "static": static_summary,
        "derived_fields": {} if static_schema == fcgs_packet.SCHEMA else {"f_dc": "RGB2SH(sigmoid(decoded albedo))"},
        "excluded": {
            "source_checkpoint": str(source_saved),
            "encoder_side_source_copies": ["source_copy/point_cloud.ply", "source_copy/attributes_params.pth"],
            "optimizer_and_training_state": True,
        },
        "component_bytes_excluding_manifest": sum(item["bytes"] for item in records),
        "rate_padding": {
            "enabled": include_rate_padding,
            "path": f"rate/{PADDING_NAME}" if include_rate_padding else None,
            "target_packet_bytes": "00000000000000000000",
        },
    }
    write_json_atomic(packet_dir / MANIFEST_NAME, manifest)
    return packet_summary(packet_dir)


def pad_packet_to_size(packet_dir: Path, target_packet_bytes: int) -> dict[str, Any]:
    if target_packet_bytes >= 10**20:
        raise ValueError("Padding target exceeds the fixed-width manifest contract")
    manifest = validate_packet(packet_dir)
    padding_rows = [row for row in manifest["components"] if row["role"] == "transmitted_rate_padding"]
    if len(padding_rows) != 1:
        raise ValueError("Packet must contain exactly one transmitted_rate_padding component")
    current = packet_summary(packet_dir)
    if target_packet_bytes < current["packet_bytes"]:
        raise ValueError("Padding target is smaller than the current complete packet")

    padding_row = padding_rows[0]
    padding_path = packet_dir / padding_row["path"]
    padding_bytes = int(padding_row["bytes"])
    for _ in range(20):
        write_zero_file_atomic(padding_path, padding_bytes)
        updated = file_record(padding_path, packet_dir, "transmitted_rate_padding")
        padding_row.clear()
        padding_row.update(updated)
        manifest["component_bytes_excluding_manifest"] = sum(int(item["bytes"]) for item in manifest["components"])
        manifest["rate_padding"] = {
            "enabled": True,
            "path": padding_row["path"],
            "target_packet_bytes": f"{target_packet_bytes:020d}",
        }
        write_json_atomic(packet_dir / MANIFEST_NAME, manifest)
        summary = packet_summary(packet_dir)
        delta = target_packet_bytes - int(summary["packet_bytes"])
        if delta == 0:
            validate_packet(packet_dir)
            return summary
        padding_bytes += delta
        if padding_bytes < 0:
            raise ValueError("Manifest growth makes the requested padding target impossible")
    raise RuntimeError("Complete-packet padding did not converge")


def read_manifest(packet_dir: Path) -> dict[str, Any]:
    manifest = load_json(packet_dir / MANIFEST_NAME)
    if manifest.get("schema") != SCHEMA or manifest.get("version") != 1:
        raise ValueError(f"Unsupported complete packet schema: {manifest.get('schema')}")
    return manifest


def validate_packet(packet_dir: Path) -> dict[str, Any]:
    manifest = read_manifest(packet_dir)
    expected_paths = {item["path"] for item in manifest["components"]} | {MANIFEST_NAME}
    actual_paths = {str(path.relative_to(packet_dir)) for path in packet_files(packet_dir)}
    if actual_paths != expected_paths:
        raise ValueError(f"Complete packet file set mismatch: expected={expected_paths}, actual={actual_paths}")
    for item in manifest["components"]:
        path = packet_dir / item["path"]
        if path.stat().st_size != int(item["bytes"]):
            raise ValueError(f"Size mismatch: {path}")
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    read_dynamic_packet(packet_dir / "dynamic")
    if manifest.get("static") is not None:
        expected_static_schema = manifest["static"].get("schema")
        if expected_static_schema not in STATIC_DISPATCH:
            raise ValueError(f"Unsupported static packet schema: {expected_static_schema}")
        read_dispatched_static_packet(packet_dir / "static", expected_static_schema)
    rate_padding = manifest.get("rate_padding") or {}
    if rate_padding.get("enabled"):
        target = int(rate_padding.get("target_packet_bytes", "0"))
        padding_rows = [row for row in manifest["components"] if row["role"] == "transmitted_rate_padding"]
        if len(padding_rows) != 1 or padding_rows[0]["path"] != rate_padding.get("path"):
            raise ValueError("Complete-packet rate padding contract mismatch")
        if target and packet_summary(packet_dir)["packet_bytes"] != target:
            raise ValueError("Complete-packet size does not match its frozen padding target")
    return manifest


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def patched_cfg_args(text: str, out_model: Path) -> str:
    # Relocate runtime data paths without changing the frozen packet bytes.
    for old, new in DATA_PREFIXES.items():
        text = text.replace(old, new)
    replacement = f"model_path='{out_model.resolve()}'"
    if not re.search(r"model_path='[^']*'", text):
        raise ValueError("Complete packet cfg_args lacks model_path")
    return re.sub(r"model_path='[^']*'", replacement, text, count=1)


def decode_packet_state(packet_dir: Path) -> dict[str, Any]:
    manifest = validate_packet(packet_dir)
    components = packet_dir / "components"
    if manifest.get("static") is not None:
        geometry, material, static_metadata = read_dispatched_static_packet(
            packet_dir / "static", manifest["static"].get("schema")
        )
    else:
        geometry = load_npz(components / STATIC_FILES["geometry"])
        material = load_npz(components / STATIC_FILES["material"])
        static_metadata = None
    lighting_path = components / STATIC_FILES["lighting"]
    lighting = load_npz(lighting_path) if lighting_path.exists() else {}
    dynamic, dynamic_metadata = read_dynamic_packet(packet_dir / "dynamic")
    if "f_dc" not in geometry:
        if "albedo" not in material:
            raise ValueError("Cannot reconstruct f_dc without decoded albedo")
        geometry["f_dc"] = reconstruct_f_dc_from_raw_albedo(material["albedo"])
    for group_name, group in (
        ("geometry", geometry),
        ("material", material),
        ("lighting", lighting),
        ("dynamic", dynamic),
    ):
        for name, value in group.items():
            arr = np.asarray(value)
            if arr.dtype.hasobject:
                raise ValueError(f"Object tensor in {group_name}: {name}")
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                raise ValueError(f"Non-finite tensor in {group_name}: {name}")
    return {
        "manifest": manifest,
        "geometry": geometry,
        "material": material,
        "lighting": lighting,
        "dynamic": dynamic,
        "dynamic_metadata": dynamic_metadata,
        "static_metadata": static_metadata,
        "attribute_scalars": manifest["attribute_scalars"],
        "source_checkpoint_read": False,
    }


def reconstruct_packet(packet_dir: Path, out_model: Path, epoch: int, overwrite: bool = False) -> dict[str, Any]:
    state = decode_packet_state(packet_dir)
    manifest = state["manifest"]
    if out_model.exists():
        if not overwrite:
            raise FileExistsError(out_model)
        shutil.rmtree(out_model)
    out_saved = out_model / "saved_model" / f"epoch_{epoch}"
    out_saved.mkdir(parents=True)

    geometry = state["geometry"]
    material = state["material"]
    lighting = state["lighting"]
    dynamic = state["dynamic"]
    write_geometry_ply(out_saved / "point_cloud.ply", geometry)

    torch = __import__("torch")
    attrs: dict[str, Any] = {}
    for group in (dynamic, material, lighting):
        for name, value in group.items():
            if name in attrs:
                raise ValueError(f"Duplicate attribute in complete packet: {name}")
            attrs[name] = torch.from_numpy(np.asarray(value))
    attrs.update(state["attribute_scalars"])
    torch.save(attrs, out_saved / "attributes_params.pth")

    components = packet_dir / "components"
    network = components / "flame_params_net.pth"
    if network.exists():
        shutil.copy2(network, out_saved / network.name)
    cfg_text = (packet_dir / manifest["decoder"]["cfg_args"]).read_text(encoding="utf-8")
    (out_model / "cfg_args").write_text(patched_cfg_args(cfg_text, out_model), encoding="utf-8")

    report = {
        "schema": "hravatar-complete-packet-reconstruction-v1",
        "packet_dir": str(packet_dir.resolve()),
        "out_model": str(out_model.resolve()),
        "out_saved_model": str(out_saved.resolve()),
        "epoch": epoch,
        "source_checkpoint_read": state["source_checkpoint_read"],
        "packet": packet_summary(packet_dir),
    }
    write_json_atomic(out_model / "reconstruction_manifest.json", report)
    return report
