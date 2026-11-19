#!/usr/bin/env python3
"""Convert an INSTA tracked subject into GaussianAvatars DynamicNerf format."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


META_KEYS = {"world_mat", "intrinsics", "shapecode"}


def as_float32(value: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def frame_keys(tracked: dict[str, Any]) -> list[str]:
    return sorted(k for k in tracked if k not in META_KEYS and k.lower().endswith((".png", ".jpg", ".jpeg")))


def split_frames(keys: list[str]) -> tuple[list[str], list[str], list[str]]:
    train, val, test = [], [], []
    for i, key in enumerate(keys):
        if i % 8 == 0:
            test.append(key)
        elif i % 8 == 4:
            val.append(key)
        else:
            train.append(key)
    return train, val, test


def pose_parts(fullpose: np.ndarray) -> dict[str, np.ndarray]:
    pose = fullpose.reshape(-1)
    if pose.size < 15:
        pose = np.pad(pose, (0, 15 - pose.size))
    # INSTA/DECA style fullpose is treated as five axis-angle blocks.
    return {
        "rotation": pose[0:3].astype(np.float32),
        "neck_pose": pose[3:6].astype(np.float32),
        "jaw_pose": pose[6:9].astype(np.float32),
        "eyes_pose": pose[9:15].astype(np.float32),
    }


def camera_angle_x(intrinsics: np.ndarray, width: int) -> float:
    fx = float(intrinsics.reshape(-1)[0])
    return float(2.0 * math.atan(width / (2.0 * fx)))


def c2w_from_world_mat(frame: dict[str, Any], tracked: dict[str, Any], flame_scale: float) -> np.ndarray:
    mat = as_float32(frame.get("world_mat", tracked.get("world_mat")), (4, 4))
    try:
        c2w = np.linalg.inv(mat).astype(np.float32)
    except np.linalg.LinAlgError:
        c2w = np.eye(4, dtype=np.float32)
    if flame_scale <= 0:
        raise ValueError(f"flame_scale must be positive, got {flame_scale}")
    c2w[:3, 3] /= np.float32(flame_scale)
    return c2w


def write_flame_param(path: Path, tracked: dict[str, Any], key: str, frame: dict[str, Any], n_verts: int) -> None:
    parts = pose_parts(as_float32(frame["fullposecode"]))
    shape = as_float32(tracked["shapecode"]).reshape(-1)
    if shape.size < 300:
        shape = np.pad(shape, (0, 300 - shape.size))
    expr = as_float32(frame["expcode"]).reshape(-1)
    if expr.size < 100:
        expr = np.pad(expr, (0, 100 - expr.size))
    static_offset = np.zeros((n_verts, 3), dtype=np.float32)
    dynamic_offset = np.zeros((n_verts, 3), dtype=np.float32)
    translation = as_float32(frame.get("translation", [[0.0, 0.0, 0.0]])).reshape(-1)[:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        shape=shape.astype(np.float32),
        expr=expr.astype(np.float32)[None, :],
        rotation=parts["rotation"][None, :],
        neck_pose=parts["neck_pose"][None, :],
        jaw_pose=parts["jaw_pose"][None, :],
        eyes_pose=parts["eyes_pose"][None, :],
        translation=translation.astype(np.float32)[None, :],
        static_offset=static_offset,
        dynamic_offset=dynamic_offset[None, :, :],
    )


def make_transform(
    out_root: Path,
    insta_dir: Path,
    tracked: dict[str, Any],
    keys: list[str],
    timestep_map: dict[str, int],
    split_name: str,
    n_verts: int,
    copy_images: bool,
    flame_scale: float,
) -> dict[str, Any]:
    frames = []
    intrinsics = as_float32(tracked["intrinsics"])
    for key in keys:
        timestep = int(timestep_map[key])
        src_img = insta_dir / "images" / key
        if not src_img.exists():
            raise FileNotFoundError(src_img)
        rel_img = Path("images") / key
        dst_img = out_root / rel_img
        if copy_images and not dst_img.exists():
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)
        width, height = Image.open(src_img).size
        flame_rel = Path("flame_params") / f"{Path(key).stem}.npz"
        frame = tracked[key]
        write_flame_param(out_root / flame_rel, tracked, key, frame, n_verts)
        frames.append(
            {
                "file_path": str(rel_img),
                "camera_angle_x": camera_angle_x(intrinsics, width),
                "transform_matrix": c2w_from_world_mat(frame, tracked, flame_scale).tolist(),
                "flame_param_path": str(flame_rel),
                "timestep_index": timestep,
                "camera_index": 0,
                "w": width,
                "h": height,
                "source_frame": key,
                "split": split_name,
            }
        )
    return {"camera_angle_x": frames[0]["camera_angle_x"] if frames else 0.0, "frames": frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--n-verts", type=int, default=5143)
    parser.add_argument(
        "--flame-scale",
        type=float,
        default=4.0,
        help="Scale convention used by HRAvatar tracked_params.json; camera translations are divided by this value for GaussianAvatars.",
    )
    parser.add_argument("--symlink-images", action="store_true")
    args = parser.parse_args()

    tracked_path = args.subject_dir / "tracked_params.json"
    tracked = json.loads(tracked_path.read_text(encoding="utf-8"))
    keys = frame_keys(tracked)
    if args.max_frames > 0:
        keys = keys[: args.max_frames]
    timestep_map = {key: i for i, key in enumerate(keys)}
    train, val, test = split_frames(keys)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "canonical_flame_param.npz").touch()
    copy_images = not args.symlink_images
    if args.symlink_images:
        image_link = args.out_dir / "images"
        if not image_link.exists():
            image_link.symlink_to((args.subject_dir / "images").resolve(), target_is_directory=True)

    for split_name, split_keys in [("train", train), ("val", val), ("test", test)]:
        payload = make_transform(
            args.out_dir,
            args.subject_dir,
            tracked,
            split_keys,
            timestep_map,
            split_name,
            args.n_verts,
            copy_images,
            args.flame_scale,
        )
        (args.out_dir / f"transforms_{split_name}.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )

    report = {
        "format": "insta-to-gaussianavatars-dynamicnerf-v0",
        "subject_dir": str(args.subject_dir.resolve()),
        "out_dir": str(args.out_dir.resolve()),
        "total_frames": len(keys),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "n_verts": args.n_verts,
        "flame_scale": args.flame_scale,
        "pose_mapping_note": "fullposecode is mapped as root, neck, jaw, eyes axis-angle blocks.",
        "camera_mapping_note": "tracked world_mat is inverted and written as transform_matrix; c2w translation is divided by flame_scale to match HRAvatar's tracked_params scale convention.",
    }
    (args.out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
