"""Exclusive stage reservation, provenance, and slot checkpoint verification."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
import sys
import traceback
from pathlib import Path

COMPLETE = "complete.json"
_CHUNK_SIZE = 4 * 1024 * 1024
_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_NUMPY_DTYPES = {
    "bool": "BOOL",
    "uint8": "U8",
    "int8": "I8",
    "uint16": "U16",
    "int16": "I16",
    "float16": "F16",
    "bfloat16": "BF16",
    "uint32": "U32",
    "int32": "I32",
    "float32": "F32",
    "uint64": "U64",
    "int64": "I64",
    "float64": "F64",
}


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, value) -> None:
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def mark_complete(result_dir: Path, record: dict) -> None:
    """Publish the completion marker in one operation after all artifacts exist."""
    pending = result_dir / ".complete.pending"
    write_json(pending, record)
    os.link(pending, result_dir / COMPLETE)
    pending.unlink()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path.absolute()), "sha256": file_sha256(path)}


@contextlib.contextmanager
def reserve_gpu(bundle_dir: Path):
    """Reserve the bundle's single GPU lock until this context exits."""
    lock = bundle_dir.resolve(strict=True) / ".gpu.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise FileExistsError(f"GPU lock already exists: {lock}") from exc
    with stream:
        owned = os.fstat(stream.fileno())
        try:
            stream.write(f"{os.getpid()}\n")
            stream.flush()
            yield lock
        finally:
            try:
                current = lock.stat(follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if os.path.samestat(owned, current):
                    lock.unlink()


def reserve_stage(result_dir: Path, adapter_dir: Path, *, resume: bool = False) -> bool:
    """Claim new directories, or return True for an existing stage to verify."""
    if result_dir.is_symlink() or adapter_dir.is_symlink():
        raise FileExistsError("Stage destination is a symbolic link")
    result_dir, adapter_dir = result_dir.resolve(), adapter_dir.resolve()
    if result_dir == adapter_dir or result_dir in adapter_dir.parents or adapter_dir in result_dir.parents:
        raise ValueError("Result and adapter directories must be separate")
    existing = result_dir.exists() or adapter_dir.exists()
    if existing:
        if resume and result_dir.is_dir() and adapter_dir.is_dir() and (result_dir / COMPLETE).is_file():
            return True
        raise FileExistsError(f"Stage already exists: {result_dir} or {adapter_dir}")
    for path in (result_dir, adapter_dir):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
    return False


class _Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, value):
        self.log.write(value)
        return self.console.write(value)

    def flush(self):
        self.log.flush()
        self.console.flush()


@contextlib.contextmanager
def stage_log(result_dir: Path):
    """Copy Python stdout and stderr to the stage log and keep console progress."""
    with (result_dir / "stage.log").open("x", encoding="utf-8", buffering=1) as log:
        stdout = _Tee(sys.stdout, log)
        stderr = _Tee(sys.stderr, log)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                yield
            except BaseException:
                traceback.print_exc(file=log)
                raise


def snapshot_sources(root: Path, paths, result_dir: Path) -> dict:
    """Copy the explicit stage dependencies before fit and record their full paths."""
    root = root.resolve(strict=True)
    destination = result_dir / "source"
    destination.mkdir()
    files = {}
    for path in sorted(set(Path(path).resolve(strict=True) for path in paths)):
        relative = path.relative_to(root).as_posix()
        copy = destination / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        with copy.open("xb") as stream:
            stream.write(path.read_bytes())
        copy.chmod(0o444)
        files[relative] = {"original": str(path), "copy": file_record(copy)}
    if not files:
        raise ValueError("A source snapshot needs at least one file")
    inventory = result_dir / "source.json"
    write_json(inventory, {"root": str(root), "files": files})
    inventory.chmod(0o444)
    for directory in sorted(destination.rglob("*"), reverse=True):
        if directory.is_dir():
            directory.chmod(0o555)
    destination.chmod(0o555)
    record = file_record(inventory)
    verify_source_snapshot(root, paths, result_dir, record)
    return record


def verify_source_snapshot(root: Path, paths, result_dir: Path, record: dict) -> None:
    """Check the source inventory, preserved copies, and current dependencies."""
    root = root.resolve(strict=True)
    inventory = result_dir / "source.json"
    if file_record(inventory) != record:
        raise ValueError("Stage source inventory hash or path changed")
    paths = {Path(path).resolve(strict=True).relative_to(root).as_posix(): Path(path).resolve() for path in paths}
    source = read_json(inventory)
    if source["root"] != str(root) or source["files"].keys() != paths.keys():
        raise ValueError("Stage source dependency set changed")
    for relative, path in paths.items():
        copy = file_record(result_dir / "source" / relative)
        expected = {"original": str(path), "copy": copy}
        if source["files"][relative] != expected or file_sha256(path) != copy["sha256"]:
            raise ValueError(f"Stage source hash or path changed: {path}")


def _hash_tensor_header(digest, name: str, dtype: str, shape) -> None:
    digest.update(json_bytes([name, dtype, list(shape)]))


def tensor_payload_hash(tensors) -> str:
    """Hash logical tensor descriptors and bytes, ordered by tensor name."""
    import numpy as np

    if not tensors:
        raise ValueError("Tensor payload must not be empty")
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        array = np.asarray(tensor)
        dtype = _NUMPY_DTYPES[array.dtype.name]
        _hash_tensor_header(digest, name, dtype, array.shape)
        contiguous = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        digest.update(memoryview(contiguous.reshape(-1).view(np.uint8)))
    return digest.hexdigest()


def _unique_dict(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate safetensors header key: {key}")
        result[key] = value
    return result


def safetensors_payload_hash(path: Path) -> str:
    """Hash logical descriptors and raw bytes without loading model tensors."""
    import math

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Missing safetensors header size: {path}")
        (header_size,) = struct.unpack("<Q", prefix)
        if not 0 < header_size <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header size: {path}")
        header = json.loads(stream.read(header_size), object_pairs_hook=_unique_dict)
        header.pop("__metadata__", None)
        if not header:
            raise ValueError(f"Empty safetensors payload: {path}")
        data_start = 8 + header_size
        ranges = []
        for name, tensor in sorted(header.items()):
            start, end = tensor["data_offsets"]
            shape, dtype = tensor["shape"], tensor["dtype"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end <= size - data_start
                or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or dtype not in _DTYPE_SIZES
                or end - start != math.prod(shape) * _DTYPE_SIZES[dtype]
            ):
                raise ValueError(f"Invalid safetensors tensor descriptor: {path} / {name}")
            ranges.append((start, end))
            _hash_tensor_header(digest, name, dtype, shape)
            stream.seek(data_start + start)
            remaining = end - start
            while remaining:
                chunk = stream.read(min(remaining, _CHUNK_SIZE))
                if not chunk:
                    raise ValueError(f"Truncated tensor payload: {path} / {name}")
                digest.update(chunk)
                remaining -= len(chunk)
        offset = 0
        for start, end in sorted(ranges):
            if start != offset:
                raise ValueError(f"Overlapping or missing safetensors payload bytes: {path}")
            offset = end
        if offset != size - data_start:
            raise ValueError(f"Unexpected trailing safetensors payload bytes: {path}")
    return digest.hexdigest()


def save_checkpoint(model, adapter_dir: Path, *, saved_slots: int) -> dict:
    """Save the active checkpoint and compare disk hashes with live slot bytes."""
    from memo_sleep.memory.slots import CONFIG_NAME, save_all, slot_state

    if any(adapter_dir.iterdir()):
        raise FileExistsError(f"Checkpoint directory is not empty: {adapter_dir}")
    model_hashes = [tensor_payload_hash(slot_state(model, slot)) for slot in range(saved_slots)]
    save_all(model, adapter_dir, n_slots=saved_slots)
    checkpoint = {"config": file_record(adapter_dir / CONFIG_NAME), "slots": {}}
    for slot, expected in enumerate(model_hashes):
        path = adapter_dir / f"slot_{slot:02d}.safetensors"
        if safetensors_payload_hash(path) != expected:
            raise ValueError(f"Saved tensor bytes differ from model state: {path}")
        checkpoint["slots"][str(slot)] = dict(file_record(path), tensor_sha256=expected)
    return checkpoint


def verify_checkpoint(adapter_dir: Path, checkpoint: dict, *, saved_slots: int) -> dict:
    """Verify the config, file identities and canonical hashes without MLX."""
    config_path = adapter_dir / "slots_config.json"
    if file_record(config_path) != checkpoint["config"]:
        raise ValueError("Checkpoint config hash or path changed")
    config = read_json(config_path)
    if config["saved_slots"] != saved_slots or config["n_active"] != saved_slots:
        raise ValueError("Unexpected checkpoint slot configuration")
    if checkpoint["slots"].keys() != {str(i) for i in range(saved_slots)}:
        raise ValueError("Unexpected checkpoint slots")
    for slot in range(saved_slots):
        path = adapter_dir / f"slot_{slot:02d}.safetensors"
        expected = checkpoint["slots"][str(slot)]
        if dict(file_record(path), tensor_sha256=safetensors_payload_hash(path)) != expected:
            raise ValueError(f"Checkpoint file or tensor hash changed: {path}")
    return config
