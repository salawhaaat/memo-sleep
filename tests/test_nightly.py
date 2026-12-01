from pathlib import Path

import pytest

from memo_sleep.data import corpus
from memo_sleep.experiments import night_zero
from memo_sleep.experiments import nightly as experiment
from memo_sleep.memory import checkpoints as checkpoints
from memo_sleep.memory import distill


def test_stage_mapping_and_own_slot_lineage():
    stage = experiment.Stage
    shared = stage("shared", 0)
    assert experiment.model_stage("base", 0) is None
    assert experiment.model_stage("base", 7) is None
    assert experiment.model_stage("frozen", 7) == shared
    assert experiment.schedule("frozen", 7) == []
    assert experiment.schedule("fresh", 0) == [shared]
    assert experiment.schedule() == [shared] + [
        stage(system, night) for night in range(1, 8) for system in corpus.TRAIN_SYSTEMS
    ]
    assert experiment.schedule(night=4) == [stage(system, 4) for system in corpus.TRAIN_SYSTEMS]
    for name in ("slot_ce", "slot_aux", "sequential"):
        assert stage(name, 1).previous == shared
        assert stage(name, 2).previous == stage(name, 1)
        assert stage(name, 7).previous == stage(name, 6)
    assert stage("fresh", 7).previous is None
    assert (stage("fresh", 7).slot, stage("fresh", 7).capacity) == (0, 1)
    assert (stage("sequential", 7).slot, stage("sequential", 7).capacity) == (0, 1)
    assert (stage("slot_aux", 7).slot, stage("slot_aux", 7).capacity) == (7, 8)


@pytest.fixture
def run(tmp_path):
    manifest = {"hyperparameters": corpus.HYPERPARAMETERS, "model": {"id": corpus.MODEL_ID}}
    bundle = night_zero.Bundle(tmp_path, manifest, {"sha256": "test"})
    run = experiment.Experiment(bundle, tmp_path / "results", tmp_path / "adapters")
    return run


def test_parent_commitment_uses_clean_verified_prior_arm(run, monkeypatch):
    current = experiment.Stage("slot_aux", 5)
    prev = experiment.Stage("slot_aux", 4)
    result, adapter = run.paths(prev)
    result.mkdir(parents=True)
    complete = result / checkpoints.COMPLETE
    checkpoints.write_json(complete, {"system": "slot_aux"})
    verified = {
        "checkpoint": {"slots": {str(i): {"tensor_sha256": f"hash{i}"} for i in range(5)}},
        "paths": {"adapter": str(adapter)},
    }

    def verify(stage):
        assert stage == prev
        return verified

    monkeypatch.setattr(run, "verify", verify)
    parent, record = run.parent(current)
    assert record == verified
    assert parent == {
        "kind": "checkpoint",
        "run_id": corpus.RUN_ID,
        "system": "slot_aux",
        "night": 4,
        "complete": checkpoints.file_record(complete),
        "slot_tensor_sha256": [f"hash{i}" for i in range(5)],
    }
    assert run.parent(experiment.Stage("fresh", 5)) == ({"kind": "base", "id": corpus.MODEL_ID}, None)


def test_sequential_changes_only_slot_zero_and_slots_keep_frozen_payloads(run):
    first, updated, other, new = (char * 64 for char in "abcd")
    seq, ce, aux = (experiment.Stage(system, 2) for system in ("sequential", "slot_ce", "slot_aux"))
    assert run.seed(seq) == 20261129
    assert run.seed(ce) == run.seed(aux) == 20261131
    experiment._validate_transition(seq, first, [first], [updated])
    with pytest.raises(ValueError, match="Sequential slot 0 did not start"):
        experiment._validate_transition(seq, first, [other], [updated])
    with pytest.raises(ValueError, match="unexpected slots"):
        experiment._validate_transition(seq, first, [first], [first, updated])
    experiment._validate_transition(aux, other, [first, updated], [first, updated, new])
    with pytest.raises(ValueError, match="frozen earlier slot changed"):
        experiment._validate_transition(aux, other, [first, updated], [updated, first, new])
    experiment._check_pair(other, {"initial_tensor_sha256": other})
    with pytest.raises(ValueError, match="different new-slot initial"):
        experiment._check_pair(other, {"initial_tensor_sha256": new})


def test_slot_assignment_pairing_and_expired_replay(run, monkeypatch):
    stage = experiment.Stage("slot_aux", 1)
    monkeypatch.setattr(corpus, "NIGHT_SCHEDULE", ((0,) * 6, (1, 2, 1, 1, 1, 1)))
    rows = [
        {"row_id": "new", "fact_id": "new", "origin_night": 1, "replay": False},
        {"row_id": "old", "fact_id": "old", "origin_night": 0, "replay": True},
    ]
    run.facts = {"new": {"valid_from": 1, "valid_to": None}, "old": {"valid_from": 0, "valid_to": None}}
    meta = {"batch_order_seed": run.seed(stage), "expected_updates": 1, "sha256": "paired", "path": "slot"}
    assignments = {system: night_zero.Assignment(rows, meta) for system in ("slot_ce", "slot_aux")}
    monkeypatch.setattr(night_zero, "load_stage_assignment", lambda bundle, system, night: assignments[system])
    assert run.assignment(stage).rows == rows
    assignments["slot_ce"] = night_zero.Assignment(rows[::-1], meta)
    with pytest.raises(ValueError, match="assignments or minibatch seeds diverged"):
        run.assignment(stage)
    run.facts["old"]["valid_to"] = 1
    with pytest.raises(ValueError, match="Invalid or expired assigned row: old"):
        run.assignment(stage)


def test_failure_retains_log_and_no_marker_or_resume(run, monkeypatch):
    stage = experiment.Stage("fresh", 1)
    monkeypatch.setattr(run, "assignment", lambda *args: {"mock": True})

    def fail(*args):
        raise RuntimeError("mock stage ran out of memory")

    monkeypatch.setattr(run, "fit_reserved", fail)
    monkeypatch.setattr(experiment, "_clear_device", lambda: None)
    with pytest.raises(RuntimeError, match="ran out of memory"):
        run.fit(stage, resume=False)
    result, adapter = run.paths(stage)
    assert result.is_dir() and adapter.is_dir()
    assert "mock stage ran out of memory" in (result / "stage.log").read_text()
    assert not (result / checkpoints.COMPLETE).exists()
    with pytest.raises(FileExistsError, match="Stage already exists"):
        run.fit(stage, resume=True)


def test_resume_checks_stage_identity_before_opening_checkpoint(run):
    stage = experiment.Stage("slot_aux", 3)
    assignment = night_zero.Assignment([], {"batch_order_seed": 20261132})
    parent = {"kind": "checkpoint", "run_id": corpus.RUN_ID, "system": "slot_aux", "night": 2}
    override = dict(parent, system="slot_ce")
    record = run.identity(stage, assignment, override)
    with pytest.raises(ValueError, match="parent lineage changed"):
        run.verify_record(stage, assignment, parent, record)


def test_aux_smoke_selection_includes_maximum_of_both_padding_widths():
    students = [([0] * size, 1) for size in (6, 7, 8, 9, 10, 11, 12, 13, 14)]
    teachers = [([0] * size, 1) for size in (30, 29, 28, 27, 26, 25, 24, 23, 22)]
    rows = distill.PreparedAux(students, teachers, [])
    assert experiment._worst_rows(rows, 8) == [0, 1, 2, 3, 4, 5, 6, 8]


def test_new_sources_snapshot_excludes_future_eval_modules():
    _, core = night_zero.core_source_paths()
    _, stage = experiment.experiment_source_paths()
    assert set(stage) - set(core) == {Path(distill.__file__), Path(experiment.__file__)}


def test_sequential_stage_updates_loaded_slot_zero_and_resume_checks_actual_exposure(run, monkeypatch):
    import json
    import struct
    import sys
    from types import SimpleNamespace

    from test_distill_targets import CharTokenizer, canonical_row

    source = run.bundle.path / "train_source.py"
    source.write_text("fixture = 1\n")
    run.source_root, run.sources = run.bundle.path, (source,)
    stage = experiment.Stage("sequential", 1)
    result_dir, adapter_dir = run.paths(stage)
    shared_result, shared_adapter = run.paths(stage.previous)
    shared_result.mkdir(parents=True)
    checkpoints.write_json(shared_result / checkpoints.COMPLETE, {"shared": True})
    original, trained = "a" * 64, b"\0\0\x80?"
    run.verified[stage.previous] = {
        "checkpoint": {"slots": {"0": {"tensor_sha256": original}}},
        "paths": {"adapter": str(shared_adapter)},
    }
    row = canonical_row("new", 1, "How do I update?", "new_value")
    assignment = night_zero.Assignment([row], {"batch_order_seed": 20261130, "expected_updates": 1})
    monkeypatch.setattr(run, "assignment", lambda *args: assignment)
    run.model_record = {"path": "/fixed/offline/base", "revision": corpus.MODEL_REVISION}
    tokenizer = CharTokenizer()
    model = SimpleNamespace(payload=None)
    calls = []

    def load(model_record):
        assert model_record == run.model_record
        calls.append("base")
        return model, tokenizer

    def configure(model, capacity, hp):
        calls.append(("capacity", capacity))

    def load_all(model, path, *, apply):
        assert apply is False
        calls.append(("load_parent", path))
        model.payload = original

    def phase(model, slot, seed):
        calls.append(("allocate", slot, seed))
        assert model.payload == original

    def sft(model, tokenizer, rows, *, stats, **options):
        assert rows == [row]
        assert model.payload == original
        calls.append(("fit", options["slot"], options["seed"], options["steps"]))
        model.payload = trained
        n = night_zero.tokenization_audit(tokenizer, rows)["total_supervised_tokens"]
        stats.update(
            slot=0,
            steps=1,
            batch_size=1,
            trainable=1,
            batch_seed=20261130,
            slot_seed=20261129,
            sec_per_step=1,
            sec_per_step_steady=1,
            tok_per_sec=n,
            peak_gb=1,
            total_examples_seen=1,
            tokens=n,
            microbatch_indices=[[0]],
            microbatch_sizes=[1],
            example_exposures=[{"index": 0, "fact_id": row["fact_id"], "count": 1}],
        )
        return [1.25]

    def save(model, path, *, saved_slots):
        assert model.payload == trained and saved_slots == 1
        config_path = path / "slots_config.json"
        checkpoints.write_json(
            config_path,
            {
                "num_slots": 1,
                "rank": 64,
                "alpha": 128,
                "keys": run.hp["projections"],
                "num_layers": None,
                "dropout": 0,
                "dtype": "float32",
                "base_model": corpus.MODEL_ID,
                "saved_slots": 1,
                "n_active": 1,
            },
        )
        weights = path / "slot_00.safetensors"
        header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        weights.write_bytes(struct.pack("<Q", len(header)) + header + trained)
        return {
            "config": checkpoints.file_record(config_path),
            "slots": {
                "0": {
                    **checkpoints.file_record(weights),
                    "tensor_sha256": checkpoints.safetensors_payload_hash(weights),
                }
            },
        }

    monkeypatch.setattr(night_zero, "load_cached_model", load)
    monkeypatch.setattr(
        sys.modules["memo_sleep.memory"],
        "slots",
        SimpleNamespace(load_all=load_all, CONFIG_NAME="slots_config.json"),
        raising=False,
    )
    monkeypatch.setattr(sys.modules["memo_sleep.memory"], "train", SimpleNamespace(sft=sft), raising=False)
    monkeypatch.setattr(experiment, "_configure_slots", configure)
    monkeypatch.setattr(experiment, "_allocate", phase)
    monkeypatch.setattr(experiment, "_check_phase", lambda *args: None)
    monkeypatch.setattr(experiment, "_slot_hash", lambda model, slot: model.payload)
    monkeypatch.setattr(experiment, "_clear_device", lambda: None)
    monkeypatch.setattr(checkpoints, "save_checkpoint", save)
    try:
        record = run.fit(stage, resume=False)
        assert calls == [
            "base",
            ("capacity", 1),
            ("load_parent", str(shared_adapter)),
            ("allocate", 0, 20261129),
            ("fit", 0, 20261130, 1),
        ]
        assert record["parent"]["system"] == "shared"
        assert record["initial_tensor_sha256"] == original
        assert sorted(path.name for path in adapter_dir.iterdir()) == ["slot_00.safetensors", "slots_config.json"]
        metrics_path = result_dir / "metrics.json"
        metrics = checkpoints.read_json(metrics_path)
        assert metrics["exposures"][0]["row_id"] == "new" and metrics["exposures"][0]["replay"] is False
        assert metrics["optimizer_batches"][0]["row_ids"] == ["new"]
        del run.verified[stage]
        assert run.fit(stage, resume=True) == record
        del run.verified[stage]
        metrics["optimizer_batches"][0]["row_ids"] = ["unassigned"]
        metrics_path.write_bytes(checkpoints.json_bytes(metrics))
        record["artifacts"]["metrics"] = checkpoints.file_record(metrics_path)
        (result_dir / checkpoints.COMPLETE).write_bytes(checkpoints.json_bytes(record))
        with pytest.raises(ValueError, match="Logged optimizer batches differ"):
            run.fit(stage, resume=True)
        assert len(calls) == 5
    finally:
        (result_dir / "source").chmod(0o755)
