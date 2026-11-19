#!/usr/bin/env python3
"""Utilities for reading saved HRAvatar models without importing HRAvatar."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


GEOMETRY_GROUP = "geometry"
MATERIAL_GROUP = "material"
DYNAMIC_GROUP = "dynamic"
LIGHTING_GROUP = "lighting"
NETWORK_GROUP = "network"
OTHER_GROUP = "other"

GEOMETRY_KEYS = {"xyz", "opacity", "scaling", "rotation", "f_dc"}
MATERIAL_KEYS = {"albedo", "roughness", "reflectance"}
LIGHTING_PREFIXES = ("Envmap-", "envmap", "Envmap")
NETWORK_FILENAMES = ("flame_params_net.pth",)
DYNAMIC_KEYS = {
    "flame_scale",
    "flame_vertexes",
    "shape_dirs",
    "expression_dirs",
    "pose_dirs",
    "lbs_weights",
    "J_regressor",
    "rot_parents",
    "shape_param",
    "flame_joint_center",
    "r_eyelid_dirs",
    "l_eyelid_dirs",
    "flame_J_regressor",
    "flame_vertexes_shaped",
}


def import_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required to read HRAvatar .pth files.") from exc
    return torch


def import_plyfile(required: bool = False):
    try:
        from plyfile import PlyData
    except ImportError as exc:
        if required:
            raise SystemExit("The 'plyfile' package is required to read point_cloud.ply.") from exc
        return None
    return PlyData


def load_torch(path: Path) -> Any:
    torch = import_torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def is_tensor_like(value: Any) -> bool:
    return hasattr(value, "detach") and hasattr(value, "shape")


def to_numpy(value: Any) -> np.ndarray:
    if is_tensor_like(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def tensor_nbytes(value: Any) -> int:
    if is_tensor_like(value):
        return int(value.numel() * value.element_size())
    arr = np.asarray(value)
    return int(arr.nbytes)


def json_scalar(value: Any) -> Any:
    if is_tensor_like(value):
        arr = to_numpy(value)
        if arr.size == 1:
            return arr.reshape(-1)[0].item()
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def summarize_array(name: str, value: Any, group: str, source: str) -> dict[str, Any]:
    arr = to_numpy(value)
    entry: dict[str, Any] = {
        "name": name,
        "group": group,
        "source": source,
        "kind": "tensor" if is_tensor_like(value) else "array",
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "numel": int(arr.size),
        "bytes": tensor_nbytes(value),
        "size_mb": tensor_nbytes(value) / (1024.0 * 1024.0),
    }
    if arr.size:
        finite = np.isfinite(arr)
        if finite.any():
            finite_arr = arr[finite]
            entry.update(
                {
                    "min": float(finite_arr.min()),
                    "max": float(finite_arr.max()),
                    "mean": float(finite_arr.mean()),
                    "std": float(finite_arr.std()),
                }
            )
    return entry


def classify_attribute_key(key: str) -> str:
    if key in MATERIAL_KEYS or key in {
        "max_reflectance",
        "min_reflectance",
        "max_roughness",
        "min_roughness",
    }:
        return MATERIAL_GROUP
    if key.startswith(LIGHTING_PREFIXES):
        return LIGHTING_GROUP
    if key in DYNAMIC_KEYS:
        return DYNAMIC_GROUP
    return OTHER_GROUP


def saved_epoch_dirs(model_path: Path) -> list[Path]:
    root = model_path / "saved_model"
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("epoch_")]
    return sorted(dirs, key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1)


def resolve_saved_model_dir(model_path: Path, epoch: int | None = None) -> Path:
    model_path = model_path.resolve()
    if (model_path / "point_cloud.ply").exists() or (model_path / "attributes_params.pth").exists():
        return model_path

    if epoch is not None:
        candidate = model_path / "saved_model" / f"epoch_{epoch}"
        if not candidate.exists():
            raise FileNotFoundError(f"Saved HRAvatar epoch directory not found: {candidate}")
        return candidate

    dirs = saved_epoch_dirs(model_path)
    if not dirs:
        raise FileNotFoundError(
            f"Could not find point_cloud.ply, attributes_params.pth, or saved_model/epoch_* under {model_path}"
        )
    return dirs[-1]


def read_ply_geometry(ply_path: Path) -> dict[str, np.ndarray]:
    PlyData = import_plyfile(required=True)
    ply = PlyData.read(ply_path)
    vertex = ply.elements[0]

    def stack_fields(names: list[str]) -> np.ndarray:
        return np.stack([np.asarray(vertex[name]) for name in names], axis=1)

    prop_names = [p.name for p in vertex.properties]
    geometry: dict[str, np.ndarray] = {}
    if {"x", "y", "z"}.issubset(prop_names):
        geometry["xyz"] = stack_fields(["x", "y", "z"]).astype(np.float32, copy=False)
    if "opacity" in prop_names:
        geometry["opacity"] = np.asarray(vertex["opacity"], dtype=np.float32)[:, None]
    scale_names = sorted([n for n in prop_names if n.startswith("scale_")], key=lambda n: int(n.split("_")[-1]))
    if scale_names:
        geometry["scaling"] = stack_fields(scale_names).astype(np.float32, copy=False)
    rot_names = sorted([n for n in prop_names if n.startswith("rot_")], key=lambda n: int(n.split("_")[-1]))
    if rot_names:
        geometry["rotation"] = stack_fields(rot_names).astype(np.float32, copy=False)
    f_dc_names = sorted([n for n in prop_names if n.startswith("f_dc_")], key=lambda n: int(n.split("_")[-1]))
    if f_dc_names:
        geometry["f_dc"] = stack_fields(f_dc_names).astype(np.float32, copy=False)
    return geometry


def load_attributes(saved_model_dir: Path) -> dict[str, Any]:
    path = saved_model_dir / "attributes_params.pth"
    if not path.exists():
        return {}
    attrs = load_torch(path)
    if not isinstance(attrs, dict):
        raise TypeError(f"Expected dict in {path}, got {type(attrs).__name__}")
    return attrs


def load_network_state(saved_model_dir: Path) -> dict[str, Any] | None:
    path = saved_model_dir / "flame_params_net.pth"
    if not path.exists():
        return None
    state = load_torch(path)
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict in {path}, got {type(state).__name__}")
    return state


def sigmoid_np(arr: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-arr))


def material_activated_stats(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if "albedo" in attrs:
        out.append(summarize_array("albedo_activated_sigmoid", sigmoid_np(to_numpy(attrs["albedo"])), MATERIAL_GROUP, "derived"))
    if "roughness" in attrs:
        raw = sigmoid_np(to_numpy(attrs["roughness"]))
        min_v = float(json_scalar(attrs.get("min_roughness", 0.0)) or 0.0)
        max_v = float(json_scalar(attrs.get("max_roughness", 1.0)) or 1.0)
        out.append(summarize_array("roughness_activated_scaled", raw * (max_v - min_v) + min_v, MATERIAL_GROUP, "derived"))
    if "reflectance" in attrs:
        raw = sigmoid_np(to_numpy(attrs["reflectance"]))
        min_v = float(json_scalar(attrs.get("min_reflectance", 0.0)) or 0.0)
        max_v = float(json_scalar(attrs.get("max_reflectance", 1.0)) or 1.0)
        out.append(summarize_array("reflectance_activated_scaled", raw * (max_v - min_v) + min_v, MATERIAL_GROUP, "derived"))
    return out


def group_size_summary(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry.get("source") == "derived":
            continue
        group = str(entry["group"])
        groups.setdefault(group, {"bytes": 0, "size_mb": 0.0, "num_entries": 0})
        groups[group]["bytes"] += int(entry.get("bytes", 0))
        groups[group]["num_entries"] += 1
    for group in groups.values():
        group["size_mb"] = group["bytes"] / (1024.0 * 1024.0)
    return groups


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz(path: Path, arrays: dict[str, Any], compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np_arrays = {name: to_numpy(value) for name, value in arrays.items()}
    if compressed:
        np.savez_compressed(path, **np_arrays)
    else:
        np.savez(path, **np_arrays)


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True
