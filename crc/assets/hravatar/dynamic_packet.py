"""Write and read standalone packets for HRAvatar dynamic attributes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = "hravatar-dynamic-packet-v1"
PAYLOAD_NAME = "payload.bin"
METADATA_NAME = "metadata.json"
DECODED_NAME = "dynamic_attrs_raw.npz"
BIT_ORDER = "little"
BYTE_ORDER = "little"
PACK_CHUNK_VALUES = 1_048_576

SUPPORTED_INT_SCHEMES = (
    "minmax",
    "per_channel_minmax",
    "per_basis_clipped_quantile",
    "per_basis_signed_power",
)

QUANTIZABLE_DYNAMIC_KEYS = (
    "shape_dirs",
    "expression_dirs",
    "pose_dirs",
    "lbs_weights",
    "r_eyelid_dirs",
    "l_eyelid_dirs",
)


def sha256_bytes(data: bytes | memoryview) -> str:
    digest = hashlib.sha256()
    digest.update(data)
    return digest.hexdigest()


def array_bytes(arr: np.ndarray) -> bytes:
    contiguous = np.ascontiguousarray(arr)
    dtype = contiguous.dtype
    if dtype.byteorder == ">" or (dtype.byteorder == "=" and not np.little_endian):
        contiguous = contiguous.byteswap().view(dtype.newbyteorder("<"))
    return contiguous.tobytes(order="C")


def source_array_sha256(arr: np.ndarray) -> str:
    return sha256_bytes(array_bytes(arr))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.savez(tmp, **arrays)
    os.replace(str(tmp) + ".npz", path)


def validate_source_arrays(arrays: dict[str, np.ndarray]) -> None:
    missing = [name for name in QUANTIZABLE_DYNAMIC_KEYS if name not in arrays]
    if missing:
        raise ValueError(f"Missing required quantizable dynamic tensors: {missing}")
    for name, arr in arrays.items():
        if arr.dtype.hasobject:
            raise ValueError(f"Object arrays are not supported: {name}")
        if name in QUANTIZABLE_DYNAMIC_KEYS:
            if not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"Quantizable tensor {name} must be floating point, got {arr.dtype}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Quantizable tensor {name} contains non-finite values")


def pack_unsigned(values: np.ndarray, bits: int) -> bytes:
    if bits < 1 or bits > 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    flat = np.asarray(values).reshape(-1)
    if flat.size == 0:
        return b""
    limit = (1 << bits) - 1
    if int(flat.min()) < 0 or int(flat.max()) > limit:
        raise ValueError(f"Packed values exceed the {bits}-bit unsigned range")
    if bits == 8:
        return flat.astype(np.uint8, copy=False).tobytes()
    if bits == 16:
        return flat.astype("<u2", copy=False).tobytes()

    storage_bits = 8 if bits < 8 else 16
    storage_dtype = np.uint8 if storage_bits == 8 else np.dtype("<u2")
    blocks: list[bytes] = []
    for start in range(0, flat.size, PACK_CHUNK_VALUES):
        block = flat[start : start + PACK_CHUNK_VALUES].astype(storage_dtype, copy=False)
        bit_matrix = np.unpackbits(block.view(np.uint8), bitorder=BIT_ORDER).reshape(-1, storage_bits)
        selected = bit_matrix[:, :bits].reshape(-1)
        blocks.append(np.packbits(selected, bitorder=BIT_ORDER).tobytes())
    return b"".join(blocks)


def unpack_unsigned(data: bytes | memoryview, count: int, bits: int) -> np.ndarray:
    if bits < 1 or bits > 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    expected_bytes = math.ceil(count * bits / 8)
    if len(data) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed bytes, got {len(data)}")
    if count == 0:
        return np.empty((0,), dtype=np.uint8 if bits <= 8 else np.uint16)
    if bits == 8:
        return np.frombuffer(data, dtype=np.uint8, count=count).copy()
    if bits == 16:
        return np.frombuffer(data, dtype="<u2", count=count).astype(np.uint16, copy=True)

    out_dtype = np.uint8 if bits <= 8 else np.uint16
    out = np.empty((count,), dtype=out_dtype)
    byte_offset = 0
    value_offset = 0
    weights = (1 << np.arange(bits, dtype=np.uint32)).reshape(1, bits)
    while value_offset < count:
        block_count = min(PACK_CHUNK_VALUES, count - value_offset)
        block_bytes = math.ceil(block_count * bits / 8)
        raw = np.frombuffer(data[byte_offset : byte_offset + block_bytes], dtype=np.uint8)
        unpacked = np.unpackbits(raw, bitorder=BIT_ORDER)[: block_count * bits]
        bit_matrix = unpacked.reshape(block_count, bits).astype(np.uint32, copy=False)
        values = np.sum(bit_matrix * weights, axis=1, dtype=np.uint32)
        out[value_offset : value_offset + block_count] = values.astype(out_dtype)
        byte_offset += block_bytes
        value_offset += block_count
    return out


def quantize_minmax(arr: np.ndarray, bits: int, per_channel: bool) -> tuple[np.ndarray, dict[str, Any]]:
    arr32 = np.asarray(arr, dtype=np.float32)
    levels = (1 << bits) - 1
    if per_channel and arr32.ndim > 0:
        reduce_axes = tuple(range(arr32.ndim - 1))
        min_v = np.min(arr32, axis=reduce_axes, keepdims=True)
        max_v = np.max(arr32, axis=reduce_axes, keepdims=True)
        axis = -1
    else:
        min_v = np.asarray(np.min(arr32), dtype=np.float32)
        max_v = np.asarray(np.max(arr32), dtype=np.float32)
        axis = None
    span = max_v - min_v
    scale = np.where(span > 0, span / float(levels), 1.0).astype(np.float32)
    quantized = np.clip(np.rint((arr32 - min_v) / scale), 0, levels)
    quantized = quantized.astype(np.uint8 if bits <= 8 else np.uint16)
    params = {
        "axis": axis,
        "min": np.asarray(min_v, dtype=np.float32).reshape(-1).astype(float).tolist(),
        "max": np.asarray(max_v, dtype=np.float32).reshape(-1).astype(float).tolist(),
    }
    return quantized, params


def dequantize_minmax(
    quantized: np.ndarray,
    shape: tuple[int, ...],
    bits: int,
    params: dict[str, Any],
    dtype: np.dtype,
) -> np.ndarray:
    levels = (1 << bits) - 1
    min_v = np.asarray(params["min"], dtype=np.float32)
    max_v = np.asarray(params["max"], dtype=np.float32)
    axis = params.get("axis")
    if axis is None:
        min_v = min_v.reshape(())
        max_v = max_v.reshape(())
    else:
        if axis != -1 or not shape:
            raise ValueError(f"Unsupported quantization axis {axis!r} for shape {shape}")
        expected_channels = shape[-1]
        if min_v.size != expected_channels or max_v.size != expected_channels:
            raise ValueError("Per-channel quantization metadata has the wrong channel count")
        broadcast_shape = (1,) * (len(shape) - 1) + (expected_channels,)
        min_v = min_v.reshape(broadcast_shape)
        max_v = max_v.reshape(broadcast_shape)
    span = max_v - min_v
    scale = np.where(span > 0, span / float(levels), 1.0).astype(np.float32)
    decoded = quantized.reshape(shape).astype(np.float32) * scale + min_v
    return decoded.astype(dtype, copy=False)


def _per_basis_broadcast(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if len(shape) != 3:
        raise ValueError(f"Per-basis coding requires an [N,3,K] tensor, got {shape}")
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size != shape[-1]:
        raise ValueError(f"Per-basis metadata has {values.size} values for shape {shape}")
    return values.reshape(1, 1, shape[-1])


def quantize_clipped_quantile(
    arr: np.ndarray,
    bits: int,
    lower_quantile: float,
    upper_quantile: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr32 = np.asarray(arr, dtype=np.float32)
    if arr32.ndim != 3:
        raise ValueError(f"Clipped-quantile coding requires [N,3,K], got {arr32.shape}")
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("Invalid clipped-quantile interval")
    bounds = np.quantile(
        arr32,
        [lower_quantile, upper_quantile],
        axis=(0, 1),
        method="linear",
    ).astype(np.float32)
    lower = bounds[0].reshape(1, 1, -1)
    upper = bounds[1].reshape(1, 1, -1)
    levels = (1 << bits) - 1
    span = upper - lower
    scale = np.where(span > 0, span / float(levels), 1.0).astype(np.float32)
    clipped = np.clip(arr32, lower, upper)
    quantized = np.clip(np.rint((clipped - lower) / scale), 0, levels)
    return quantized.astype(np.uint8 if bits <= 8 else np.uint16), {
        "axis": -1,
        "lower": lower.reshape(-1).astype(float).tolist(),
        "upper": upper.reshape(-1).astype(float).tolist(),
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "quantile_method": "linear",
        "reduction_axes": [0, 1],
        "metadata_dtype": "float32",
        "zero_span_decode": "lower_bound",
    }


def dequantize_clipped_quantile(
    quantized: np.ndarray,
    shape: tuple[int, ...],
    bits: int,
    params: dict[str, Any],
    dtype: np.dtype,
) -> np.ndarray:
    lower = _per_basis_broadcast(np.asarray(params["lower"], dtype=np.float32), shape)
    upper = _per_basis_broadcast(np.asarray(params["upper"], dtype=np.float32), shape)
    levels = (1 << bits) - 1
    span = upper - lower
    scale = np.where(span > 0, span / float(levels), 1.0).astype(np.float32)
    decoded = quantized.reshape(shape).astype(np.float32) * scale + lower
    decoded = np.where(span > 0, decoded, lower)
    return decoded.astype(dtype, copy=False)


def quantize_signed_power(
    arr: np.ndarray,
    bits: int,
    gamma: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr32 = np.asarray(arr, dtype=np.float32)
    if arr32.ndim != 3:
        raise ValueError(f"Signed-power coding requires [N,3,K], got {arr32.shape}")
    if not gamma > 0:
        raise ValueError("Signed-power gamma must be positive")
    min_v = np.min(arr32, axis=(0, 1), keepdims=True)
    max_v = np.max(arr32, axis=(0, 1), keepdims=True)
    center = ((min_v + max_v) * 0.5).astype(np.float32)
    half_span = ((max_v - min_v) * 0.5).astype(np.float32)
    normalized = np.divide(
        arr32 - center,
        half_span,
        out=np.zeros_like(arr32),
        where=half_span > 0,
    )
    normalized = np.clip(normalized, -1.0, 1.0)
    transformed = np.sign(normalized) * np.power(np.abs(normalized), gamma)
    levels = (1 << bits) - 1
    quantized = np.clip(np.rint((transformed + 1.0) * (0.5 * levels)), 0, levels)
    return quantized.astype(np.uint8 if bits <= 8 else np.uint16), {
        "axis": -1,
        "center": center.reshape(-1).astype(float).tolist(),
        "half_span": half_span.reshape(-1).astype(float).tolist(),
        "gamma": float(gamma),
        "quantized_range": [-1.0, 1.0],
        "metadata_dtype": "float32",
        "zero_span_decode": "center",
    }


def dequantize_signed_power(
    quantized: np.ndarray,
    shape: tuple[int, ...],
    bits: int,
    params: dict[str, Any],
    dtype: np.dtype,
) -> np.ndarray:
    center = _per_basis_broadcast(np.asarray(params["center"], dtype=np.float32), shape)
    half_span = _per_basis_broadcast(np.asarray(params["half_span"], dtype=np.float32), shape)
    gamma = float(params["gamma"])
    if not gamma > 0:
        raise ValueError("Invalid signed-power gamma in packet metadata")
    levels = (1 << bits) - 1
    transformed = quantized.reshape(shape).astype(np.float32) * (2.0 / float(levels)) - 1.0
    normalized = np.sign(transformed) * np.power(np.abs(transformed), 1.0 / gamma)
    decoded = center + half_span * normalized
    decoded = np.where(half_span > 0, decoded, center)
    return decoded.astype(dtype, copy=False)


def encoded_tensor(
    arr: np.ndarray,
    mode: str,
    bits: int,
    scheme: str,
    options: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    source_dtype = np.dtype(arr.dtype)
    if mode == "raw":
        data = array_bytes(arr)
        return data, {"coding": "raw", "stored_dtype": source_dtype.str}
    if mode == "fp16":
        encoded = np.ascontiguousarray(arr.astype("<f2"))
        return encoded.tobytes(), {"coding": "fp16", "stored_dtype": "<f2"}
    if mode != "int":
        raise ValueError(f"Unknown packet mode: {mode}")
    if scheme not in SUPPORTED_INT_SCHEMES:
        raise ValueError(f"Unsupported integer quantization scheme: {scheme}")
    options = options or {}
    if scheme in {"minmax", "per_channel_minmax"}:
        quantized, params = quantize_minmax(arr, bits, scheme == "per_channel_minmax")
    elif scheme == "per_basis_clipped_quantile":
        quantized, params = quantize_clipped_quantile(
            arr,
            bits,
            float(options.get("lower_quantile", 0.0005)),
            float(options.get("upper_quantile", 0.9995)),
        )
    else:
        quantized, params = quantize_signed_power(arr, bits, float(options.get("gamma", 0.75)))
    data = pack_unsigned(quantized, bits)
    return data, {
        "coding": scheme,
        "bits": bits,
        "stored_dtype": "uint",
        "quant_params": params,
    }


def decoded_tensor(data: bytes | memoryview, entry: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(v) for v in entry["shape"])
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    source_dtype = np.dtype(entry["source_dtype"])
    coding = entry["coding"]
    if coding == "raw":
        expected = count * source_dtype.itemsize
        if len(data) != expected:
            raise ValueError(f"Raw tensor {entry['name']} has {len(data)} bytes, expected {expected}")
        return np.frombuffer(data, dtype=source_dtype, count=count).copy().reshape(shape)
    if coding == "fp16":
        expected = count * 2
        if len(data) != expected:
            raise ValueError(f"FP16 tensor {entry['name']} has {len(data)} bytes, expected {expected}")
        return np.frombuffer(data, dtype="<f2", count=count).astype(source_dtype).reshape(shape)
    bits = int(entry["bits"])
    quantized = unpack_unsigned(data, count, bits)
    if coding in {"minmax", "per_channel_minmax"}:
        return dequantize_minmax(quantized, shape, bits, entry["quant_params"], source_dtype)
    if coding == "per_basis_clipped_quantile":
        return dequantize_clipped_quantile(quantized, shape, bits, entry["quant_params"], source_dtype)
    if coding == "per_basis_signed_power":
        return dequantize_signed_power(quantized, shape, bits, entry["quant_params"], source_dtype)
    raise ValueError(f"Unsupported tensor coding in packet: {coding}")


def prepare_packet_dir(packet_dir: Path, overwrite: bool) -> None:
    if packet_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Packet directory already exists: {packet_dir}")
        shutil.rmtree(packet_dir)
    packet_dir.mkdir(parents=True)


def write_packet(
    input_npz: Path,
    packet_dir: Path,
    mode: str,
    bits: int = 8,
    scheme: str = "per_channel_minmax",
    overwrite: bool = False,
) -> dict[str, Any]:
    arrays = load_npz(input_npz)
    validate_source_arrays(arrays)
    if mode != "int" and bits != 8:
        raise ValueError("--bits is only meaningful with --mode int")
    prepare_packet_dir(packet_dir, overwrite)

    payload_path = packet_dir / PAYLOAD_NAME
    entries: list[dict[str, Any]] = []
    offset = 0
    payload_digest = hashlib.sha256()
    with payload_path.open("wb") as stream:
        for name in sorted(arrays):
            arr = np.asarray(arrays[name])
            eligible = name in QUANTIZABLE_DYNAMIC_KEYS
            tensor_mode = mode if eligible else "raw"
            data, coding = encoded_tensor(arr, tensor_mode, bits, scheme)
            stream.write(data)
            payload_digest.update(data)
            entries.append(
                {
                    "name": name,
                    "class": "transmitted_lossy" if eligible and mode != "raw" else "transmitted_lossless",
                    "eligible_continuous": eligible,
                    "shape": list(arr.shape),
                    "source_dtype": np.dtype(arr.dtype).str,
                    "source_nbytes": int(arr.nbytes),
                    "source_sha256": source_array_sha256(arr),
                    "offset": offset,
                    "nbytes": len(data),
                    **coding,
                }
            )
            offset += len(data)

    metadata = {
        "schema": SCHEMA,
        "version": 1,
        "byte_order": BYTE_ORDER,
        "bit_order": BIT_ORDER,
        "padding": "zero bits at each tensor byte boundary",
        "mode": mode,
        "bits": bits if mode == "int" else None,
        "scheme": scheme if mode == "int" else None,
        "source_name": input_npz.name,
        "quantizable_dynamic_keys": list(QUANTIZABLE_DYNAMIC_KEYS),
        "payload_file": PAYLOAD_NAME,
        "payload_nbytes": offset,
        "payload_sha256": payload_digest.hexdigest(),
        "tensors": entries,
    }
    write_json_atomic(packet_dir / METADATA_NAME, metadata)
    return packet_summary(packet_dir, metadata)


def write_policy_packet(
    input_npz: Path,
    packet_dir: Path,
    policy: dict[str, dict[str, Any]],
    scheme: str = "per_channel_minmax",
    overwrite: bool = False,
) -> dict[str, Any]:
    arrays = load_npz(input_npz)
    validate_source_arrays(arrays)
    if set(policy) != set(QUANTIZABLE_DYNAMIC_KEYS):
        raise ValueError("Mixed packet policy must specify every quantizable dynamic carrier")
    normalized_policy: dict[str, dict[str, Any]] = {}
    for name in QUANTIZABLE_DYNAMIC_KEYS:
        spec = dict(policy[name])
        mode = str(spec.get("mode"))
        if mode not in {"raw", "fp16", "int"}:
            raise ValueError(f"Unsupported mixed packet mode for {name}: {mode}")
        bits = int(spec.get("bits", 8))
        if mode == "int" and not 1 <= bits <= 16:
            raise ValueError(f"Invalid integer bit depth for {name}: {bits}")
        tensor_scheme = str(spec.get("scheme", scheme)) if mode == "int" else None
        if mode == "int" and tensor_scheme not in SUPPORTED_INT_SCHEMES:
            raise ValueError(f"Unsupported integer scheme for {name}: {tensor_scheme}")
        normalized: dict[str, Any] = {
            "mode": mode,
            "bits": bits if mode == "int" else None,
            "scheme": tensor_scheme,
        }
        if tensor_scheme == "per_basis_clipped_quantile":
            lower = float(spec.get("lower_quantile", 0.0005))
            upper = float(spec.get("upper_quantile", 0.9995))
            if not 0.0 <= lower < upper <= 1.0:
                raise ValueError(f"Invalid clipped-quantile interval for {name}")
            normalized.update(
                lower_quantile=lower,
                upper_quantile=upper,
                quantile_method="linear",
            )
        elif tensor_scheme == "per_basis_signed_power":
            gamma = float(spec.get("gamma", 0.75))
            if not gamma > 0:
                raise ValueError(f"Invalid signed-power gamma for {name}")
            normalized["gamma"] = gamma
        normalized_policy[name] = normalized

    prepare_packet_dir(packet_dir, overwrite)
    payload_path = packet_dir / PAYLOAD_NAME
    entries: list[dict[str, Any]] = []
    offset = 0
    payload_digest = hashlib.sha256()
    with payload_path.open("wb") as stream:
        for name in sorted(arrays):
            arr = np.asarray(arrays[name])
            eligible = name in QUANTIZABLE_DYNAMIC_KEYS
            if eligible:
                spec = normalized_policy[name]
                tensor_mode = spec["mode"]
                tensor_bits = int(spec["bits"] or 8)
                tensor_scheme = str(spec.get("scheme") or scheme)
            else:
                tensor_mode = "raw"
                tensor_bits = 8
                tensor_scheme = scheme
            data, coding = encoded_tensor(arr, tensor_mode, tensor_bits, tensor_scheme, spec if eligible else None)
            stream.write(data)
            payload_digest.update(data)
            entries.append(
                {
                    "name": name,
                    "class": "transmitted_lossy" if eligible and tensor_mode != "raw" else "transmitted_lossless",
                    "eligible_continuous": eligible,
                    "shape": list(arr.shape),
                    "source_dtype": np.dtype(arr.dtype).str,
                    "source_nbytes": int(arr.nbytes),
                    "source_sha256": source_array_sha256(arr),
                    "offset": offset,
                    "nbytes": len(data),
                    **coding,
                }
            )
            offset += len(data)

    metadata = {
        "schema": SCHEMA,
        "version": 1,
        "byte_order": BYTE_ORDER,
        "bit_order": BIT_ORDER,
        "padding": "zero bits at each tensor byte boundary",
        "mode": "mixed",
        "bits": None,
        "scheme": scheme,
        "policy": normalized_policy,
        "source_name": input_npz.name,
        "quantizable_dynamic_keys": list(QUANTIZABLE_DYNAMIC_KEYS),
        "payload_file": PAYLOAD_NAME,
        "payload_nbytes": offset,
        "payload_sha256": payload_digest.hexdigest(),
        "tensors": entries,
    }
    write_json_atomic(packet_dir / METADATA_NAME, metadata)
    return packet_summary(packet_dir, metadata)


def read_metadata(packet_dir: Path) -> dict[str, Any]:
    metadata_path = packet_dir / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != SCHEMA or metadata.get("version") != 1:
        raise ValueError(f"Unsupported packet schema: {metadata.get('schema')} v{metadata.get('version')}")
    if metadata.get("byte_order") != BYTE_ORDER or metadata.get("bit_order") != BIT_ORDER:
        raise ValueError("Packet byte/bit order is not supported")
    if tuple(metadata.get("quantizable_dynamic_keys", ())) != QUANTIZABLE_DYNAMIC_KEYS:
        raise ValueError("Packet quantization whitelist does not match the decoder contract")
    return metadata


def validate_packet_layout(metadata: dict[str, Any], payload: bytes) -> None:
    if len(payload) != int(metadata["payload_nbytes"]):
        raise ValueError("Payload size does not match metadata")
    if sha256_bytes(payload) != metadata["payload_sha256"]:
        raise ValueError("Payload checksum mismatch")
    expected_offset = 0
    seen: set[str] = set()
    for entry in metadata["tensors"]:
        name = entry["name"]
        if name in seen:
            raise ValueError(f"Duplicate tensor entry: {name}")
        seen.add(name)
        if int(entry["offset"]) != expected_offset:
            raise ValueError(f"Packet tensor offsets are not contiguous at {name}")
        if entry.get("eligible_continuous") != (name in QUANTIZABLE_DYNAMIC_KEYS):
            raise ValueError(f"Packet eligibility mismatch for {name}")
        if name not in QUANTIZABLE_DYNAMIC_KEYS and entry["coding"] != "raw":
            raise ValueError(f"Non-whitelisted tensor is not lossless: {name}")
        expected_offset += int(entry["nbytes"])
    if expected_offset != len(payload):
        raise ValueError("Tensor entries do not cover the complete payload")


def read_packet(packet_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    metadata = read_metadata(packet_dir)
    payload = (packet_dir / metadata["payload_file"]).read_bytes()
    validate_packet_layout(metadata, payload)
    arrays: dict[str, np.ndarray] = {}
    for entry in metadata["tensors"]:
        start = int(entry["offset"])
        end = start + int(entry["nbytes"])
        arr = decoded_tensor(memoryview(payload)[start:end], entry)
        if arr.shape != tuple(entry["shape"]):
            raise ValueError(f"Decoded shape mismatch for {entry['name']}")
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise ValueError(f"Decoded tensor contains non-finite values: {entry['name']}")
        if entry["coding"] == "raw" and source_array_sha256(arr) != entry["source_sha256"]:
            raise ValueError(f"Lossless tensor checksum mismatch: {entry['name']}")
        arrays[entry["name"]] = arr
    return arrays, metadata


def unpack_packet(packet_dir: Path, out_dir: Path, overwrite: bool = False) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Decode output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, metadata = read_packet(packet_dir)
    decoded_path = out_dir / DECODED_NAME
    save_npz_atomic(decoded_path, arrays)
    report = {
        "schema": "hravatar-dynamic-packet-decode-report-v1",
        "packet_dir": str(packet_dir.resolve()),
        "decoded_file": str(decoded_path.resolve()),
        "tensor_count": len(arrays),
        "packet": packet_summary(packet_dir, metadata),
    }
    write_json_atomic(out_dir / "decode_report.json", report)
    return report


def compare_packet_to_source(source_npz: Path, packet_dir: Path) -> dict[str, Any]:
    source = load_npz(source_npz)
    decoded, metadata = read_packet(packet_dir)
    if set(source) != set(decoded):
        raise ValueError("Source and packet tensor sets do not match")
    entries = {entry["name"]: entry for entry in metadata["tensors"]}
    tensors: dict[str, Any] = {}
    lossless_pass = True
    for name in sorted(source):
        raw = np.asarray(source[name])
        dec = np.asarray(decoded[name])
        if raw.shape != dec.shape or raw.dtype != dec.dtype:
            raise ValueError(f"Decoded tensor contract mismatch: {name}")
        exact = bool(np.array_equal(raw, dec))
        entry = entries[name]
        if entry["coding"] == "raw" and not exact:
            lossless_pass = False
        raw64 = raw.astype(np.float64, copy=False)
        dec64 = dec.astype(np.float64, copy=False)
        error = dec64 - raw64
        tensors[name] = {
            "coding": entry["coding"],
            "class": entry["class"],
            "exact": exact,
            "mae": float(np.mean(np.abs(error))) if error.size else 0.0,
            "rmse": float(np.sqrt(np.mean(error * error))) if error.size else 0.0,
            "max_abs": float(np.max(np.abs(error))) if error.size else 0.0,
        }
    return {
        "schema": "hravatar-dynamic-packet-source-comparison-v1",
        "source": str(source_npz.resolve()),
        "packet_dir": str(packet_dir.resolve()),
        "lossless_pass": lossless_pass,
        "packet": packet_summary(packet_dir, metadata),
        "tensors": tensors,
    }


def packet_summary(packet_dir: Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = metadata or read_metadata(packet_dir)
    payload_path = packet_dir / PAYLOAD_NAME
    metadata_path = packet_dir / METADATA_NAME
    payload_bytes = payload_path.stat().st_size
    metadata_bytes = metadata_path.stat().st_size
    source_bytes = sum(int(entry["source_nbytes"]) for entry in metadata["tensors"])
    packet_bytes = payload_bytes + metadata_bytes
    return {
        "schema": metadata["schema"],
        "mode": metadata["mode"],
        "bits": metadata.get("bits"),
        "scheme": metadata.get("scheme"),
        "tensor_count": len(metadata["tensors"]),
        "source_tensor_bytes": source_bytes,
        "payload_bytes": payload_bytes,
        "metadata_bytes": metadata_bytes,
        "packet_bytes": packet_bytes,
        "compression_ratio": source_bytes / packet_bytes if packet_bytes else None,
    }
