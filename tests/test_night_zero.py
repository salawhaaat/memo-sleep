import json
import struct
from pathlib import Path

import numpy as np
import pytest

from memo_sleep.data import corpus
from memo_sleep.experiments import night_zero
from memo_sleep.memory import checkpoints as checkpoints


def _write_tensors(path, tensors, *, metadata=None, padding=0):
    header = {}
    payload = bytearray()
    for name, array in tensors.items():
        start = len(payload)
        payload.extend(array.tobytes())
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [start, len(payload)],
        }
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode() + b" " * padding
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def test_tensor_digest_uses_payload_and_ignores_serialization_header(tmp_path):
    tensors = {"a": np.array([[0, 1]], dtype="<f4"), "b": np.array([2], dtype="<f4")}
    first, second = tmp_path / "one.safetensors", tmp_path / "two.safetensors"
    _write_tensors(first, tensors)
    _write_tensors(second, dict(reversed(list(tensors.items()))), metadata={"format": "mlx"}, padding=20)
    expected = checkpoints.tensor_payload_hash(tensors)
    assert checkpoints.file_sha256(first) != checkpoints.file_sha256(second)
    assert checkpoints.safetensors_payload_hash(first) == expected
    assert checkpoints.safetensors_payload_hash(second) == expected
    saved = first.read_bytes()
    first.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
    assert checkpoints.safetensors_payload_hash(first) != expected


def test_gpu_lock_is_exclusive_and_released_on_exception(tmp_path):
    with pytest.raises(RuntimeError, match="failed fit"):
        with checkpoints.reserve_gpu(tmp_path) as lock:
            assert lock.is_file()
            with pytest.raises(FileExistsError, match="GPU lock"):
                with checkpoints.reserve_gpu(tmp_path / "."):
                    pytest.fail("The second owner received the lock")
            assert lock.is_file()
            raise RuntimeError("failed fit")
    assert not lock.exists()
    with checkpoints.reserve_gpu(tmp_path):
        assert lock.is_file()


def test_destinations_are_exclusive_and_partial_cannot_resume(tmp_path):
    result, adapter = tmp_path / "results/night_00", tmp_path / "adapters/night_00"
    assert not checkpoints.reserve_stage(result, adapter)
    with pytest.raises(FileExistsError):
        checkpoints.reserve_stage(result, adapter, resume=True)
    checkpoints.mark_complete(result, {"done": True})
    with pytest.raises(FileExistsError):
        checkpoints.reserve_stage(result, adapter)
    assert checkpoints.reserve_stage(result, adapter, resume=True)
    assert checkpoints.read_json(result / checkpoints.COMPLETE) == {"done": True}
    another = tmp_path / "linked"
    another.symlink_to(result, target_is_directory=True)
    with pytest.raises(FileExistsError, match="symbolic link"):
        checkpoints.reserve_stage(another, tmp_path / "unused", resume=True)


@pytest.fixture
def completed_stage(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    corpus_rows = [{"row_id": f"row-{i}", "fact_id": "fact", "origin_night": 0} for i in range(3)]
    rows_file = bundle_dir / "train/night_00.jsonl"
    rows_file.parent.mkdir()
    rows_file.write_text("".join(json.dumps(row) + "\n" for row in corpus_rows))
    assignment_file = bundle_dir / "assignments/shared/night_00.json"
    assignment_file.parent.mkdir(parents=True)
    checkpoints.write_json(
        assignment_file,
        {
            "night": 0,
            "batch_order_seed": corpus.SEED,
            "expected_updates": 1,
            "rows": [{"row_id": row["row_id"], "replay": False} for row in corpus_rows],
        },
    )
    outputs = {
        file.relative_to(bundle_dir).as_posix(): checkpoints.file_sha256(file) for file in (rows_file, assignment_file)
    }
    manifest = {
        "schema_version": 1,
        "run_id": corpus.RUN_ID,
        "reader_system": corpus.READER_SYSTEM,
        "model": {"id": corpus.MODEL_ID, "revision": corpus.MODEL_REVISION},
        "seed": corpus.SEED,
        "hyperparameters": corpus.HYPERPARAMETERS,
        "code_sha256": checkpoints.file_sha256(Path(corpus.__file__)),
        "dataset_sha256": corpus.sha256(checkpoints.json_bytes(outputs)),
        "output_hashes": outputs,
        "source_observation_dates": {"0": corpus.NIGHT_ZERO_DATE},
        "assignments": {
            arm: {"0": "assignments/shared/night_00.json"}
            for arm in ("shared", "fresh", "sequential", "slot_ce", "slot_aux")
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    checkpoints.write_json(manifest_path, manifest)
    model = {**manifest["model"], "path": str(tmp_path / "cached-model"), "artifacts": {}}
    monkeypatch.setattr(night_zero, "_NIGHT0_ROWS", len(corpus_rows))
    monkeypatch.setattr(night_zero, "_NIGHT0_UPDATES", 1)
    monkeypatch.setattr(night_zero, "_corpus_rows", lambda bundle: corpus_rows)
    monkeypatch.setattr(night_zero, "resolve_cached_model", lambda *args: model)

    source = tmp_path / "fixture_source.py"
    source.write_text("value = 1\n")
    monkeypatch.setattr(night_zero, "core_source_paths", lambda: (tmp_path, (source,)))
    result_root, adapter_root = tmp_path / "results", tmp_path / "adapters"
    result_dir = result_root / corpus.RUN_ID / "shared/night_00"
    adapter_dir = adapter_root / corpus.RUN_ID / "shared/night_00"
    checkpoints.reserve_stage(result_dir, adapter_dir)

    tensors = {"a": np.array([0.5], dtype="<f4")}
    weights_path = adapter_dir / "slot_00.safetensors"
    _write_tensors(weights_path, tensors)
    config_path = adapter_dir / "slots_config.json"
    checkpoints.write_json(
        config_path,
        {
            "num_slots": 1,
            "rank": 64,
            "alpha": 128,
            "keys": corpus.HYPERPARAMETERS["projections"],
            "num_layers": None,
            "dropout": 0,
            "dtype": "float32",
            "base_model": corpus.MODEL_ID,
            "saved_slots": 1,
            "n_active": 1,
        },
    )
    bundle = night_zero.load_bundle(bundle_dir)
    assignment = night_zero.load_stage_assignment(bundle, "shared", 0)
    audit = {
        "rows": [
            dict(row, length=6, offset=4, supervised_tokens=2, eos_ok=True, prefix_ok=True) for row in corpus_rows
        ],
        "row_count": len(corpus_rows),
        "max_seq_length": 1024,
        "eos_token_id": 105,
        "max_observed_length": 6,
        "total_supervised_tokens": 2 * len(corpus_rows),
    }
    stats = {
        "steps": 1,
        "batch_size": len(corpus_rows),
        "slot": 0,
        "sec_per_step": 1.0,
        "sec_per_step_steady": 1.0,
        "tok_per_sec": 6.0,
        "peak_gb": 1.0,
        "trainable": 1,
        "batch_seed": corpus.SEED,
        "slot_seed": corpus.SEED,
        "total_examples_seen": len(corpus_rows),
        "tokens": 2 * len(corpus_rows),
        "example_exposures": [{"index": i, "fact_id": row["fact_id"], "count": 1} for i, row in enumerate(corpus_rows)],
        "microbatch_indices": [list(range(len(corpus_rows)))],
        "microbatch_sizes": [len(corpus_rows)],
    }
    metrics = night_zero.training_metrics(assignment, audit, [1.5], stats)
    payload_digest = checkpoints.tensor_payload_hash(tensors)
    initial = {"slot": 0, "tensor_sha256": payload_digest}
    artifacts = {"tokenization": audit, "metrics": metrics, "model": model, "initial_slot": initial}
    for name, content in artifacts.items():
        checkpoints.write_json(result_dir / f"{name}.json", content)
    record = night_zero._night_zero_identity(bundle, assignment, result_dir, adapter_dir)
    record.update(
        model=model,
        source=checkpoints.snapshot_sources(tmp_path, (source,), result_dir),
        initial_tensor_sha256=payload_digest,
        checkpoint={
            "config": checkpoints.file_record(config_path),
            "slots": {
                "0": dict(checkpoints.file_record(weights_path), tensor_sha256=payload_digest),
            },
        },
        artifacts={name: checkpoints.file_record(result_dir / f"{name}.json") for name in artifacts},
    )
    checkpoints.mark_complete(result_dir, record)
    yield (
        manifest_path,
        result_dir,
        weights_path,
        source,
        dict(
            result_root=result_root,
            adapter_root=adapter_root,
            resume=True,
        ),
    )
    (result_dir / "source").chmod(0o755)


@pytest.mark.parametrize(
    "changed, message",
    [
        ("manifest", "manifest, assignment"),
        ("tensor", "Checkpoint file or tensor hash changed"),
        ("exposure", "Missing, extra or invalid row exposure"),
        ("source", "Stage source hash or path changed"),
    ],
)
def test_resume_revalidates_completed_evidence(completed_stage, changed, message):
    manifest_path, result_dir, weights_path, source, options = completed_stage
    assert night_zero.run_night_zero(manifest_path, **options)["system"] == "shared"
    if changed == "manifest":
        with manifest_path.open("a") as stream:
            stream.write("\n")
    elif changed == "tensor":
        saved = weights_path.read_bytes()
        weights_path.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        marker = result_dir / checkpoints.COMPLETE
        record = checkpoints.read_json(marker)
        # Refresh the file SHA to ensure validation still checks tensor bytes.
        record["checkpoint"]["slots"]["0"]["sha256"] = checkpoints.file_sha256(weights_path)
        marker.write_bytes(checkpoints.json_bytes(record))
    elif changed == "exposure":
        metrics_path = result_dir / "metrics.json"
        metrics = checkpoints.read_json(metrics_path)
        metrics["exposures"].pop()
        metrics_path.write_bytes(checkpoints.json_bytes(metrics))
        marker = result_dir / checkpoints.COMPLETE
        record = checkpoints.read_json(marker)
        # Refresh the file SHA to ensure validation still checks exact exposure.
        record["artifacts"]["metrics"] = checkpoints.file_record(metrics_path)
        marker.write_bytes(checkpoints.json_bytes(record))
    else:
        source.write_text("value = 2\n")
    with pytest.raises(ValueError, match=message):
        night_zero.run_night_zero(manifest_path, **options)
    assert not (manifest_path.parent / ".gpu.lock").exists()


def test_cached_resolution_requires_local_files_and_pinned_revision(tmp_path, monkeypatch):
    import huggingface_hub

    cache = tmp_path / corpus.MODEL_REVISION
    cache.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        (cache / name).write_text(name)
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    identity = {"id": corpus.MODEL_ID, "revision": corpus.MODEL_REVISION}
    record = night_zero.resolve_cached_model(identity)
    assert calls == [
        {
            "repo_id": corpus.MODEL_ID,
            "revision": corpus.MODEL_REVISION,
            "local_files_only": True,
            "allow_patterns": night_zero._MODEL_FILES,
        }
    ]
    assert record["path"] == str(cache)
    assert record["artifacts"]["model.safetensors"]["sha256"] == checkpoints.file_sha256(cache / "model.safetensors")
