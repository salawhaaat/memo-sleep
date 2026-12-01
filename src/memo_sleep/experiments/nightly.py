"""Fit and verify the fixed eight-night direct-QA training stages."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from memo_sleep.data import corpus
from memo_sleep.experiments import night_zero
from memo_sleep.memory import checkpoints as checkpoints
from memo_sleep.memory import distill

_SHARED = "shared"
_SLOT_SYSTEMS = ("slot_ce", "slot_aux")
_SYSTEMS = (_SHARED, *corpus.NO_TRAIN_SYSTEMS, *corpus.TRAIN_SYSTEMS)


@dataclass(frozen=True)
class Stage:
    system: str
    night: int

    @property
    def slot(self) -> int:
        return self.night if self.system in _SLOT_SYSTEMS else 0

    @property
    def capacity(self) -> int:
        return len(corpus.NIGHT_SCHEDULE) if self.system in _SLOT_SYSTEMS else 1

    @property
    def previous(self) -> Stage | None:
        if self.system in (_SHARED, "fresh"):
            return None
        return Stage(_SHARED, 0) if self.night == 1 else Stage(self.system, self.night - 1)

    @property
    def peer(self) -> Stage | None:
        if self.system in _SLOT_SYSTEMS:
            return Stage("slot_ce" if self.system == "slot_aux" else "slot_aux", self.night)
        return None


def model_stage(system: str, night: int) -> Stage | None:
    """Map an arm and night to its actual adapter stage, if any."""
    if system not in _SYSTEMS or not 0 <= night < len(corpus.NIGHT_SCHEDULE):
        raise ValueError(f"Unknown clean system or night: {system}, {night}")
    if system == "base":
        return None
    if system in (_SHARED, "frozen") or night == 0:
        return Stage(_SHARED, 0)
    return Stage(system, night)


def schedule(system: str | None = None, night: int | None = None) -> list[Stage]:
    """Return the planned stages in night order with a single shared night 0."""
    nights = range(len(corpus.NIGHT_SCHEDULE)) if night is None else (night,)
    systems = corpus.TRAIN_SYSTEMS if system is None else (system,)
    return list(
        dict.fromkeys(
            stage for n in nights for arm in systems if (stage := model_stage(arm, n)) is not None and arm != "frozen"
        )
    )


def experiment_source_paths() -> tuple[Path, tuple[Path, ...]]:
    root, paths = night_zero.core_source_paths()
    return root, (*paths, Path(__file__), Path(distill.__file__))


def _clear_device() -> None:
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()


def _hashes(checkpoint: dict) -> list[str]:
    return [checkpoint["slots"][str(i)]["tensor_sha256"] for i in range(len(checkpoint["slots"]))]


def _validate_transition(stage: Stage, initial: str, previous: list[str], final: list[str]) -> None:
    if not isinstance(initial, str) or len(initial) != 64 or any(c not in "0123456789abcdef" for c in initial):
        raise ValueError("Invalid initial slot tensor hash")
    if len(final) != stage.slot + 1 or final[stage.slot] == initial:
        raise ValueError("The trained slot did not change or unexpected slots were saved")
    if stage.system == "sequential" and previous != [initial]:
        raise ValueError("Sequential slot 0 did not start from its prior checkpoint")
    if stage.system in _SLOT_SYSTEMS and final[: stage.slot] != previous:
        raise ValueError("A frozen earlier slot changed during training")


def _validate_config(config: dict, stage: Stage, hp: dict) -> None:
    expected = {
        "num_slots": stage.capacity,
        "rank": hp["rank"],
        "alpha": hp["alpha"],
        "keys": hp["projections"],
        "num_layers": None,
        "dropout": hp["dropout"],
        "dtype": hp["slot_dtype"],
        "base_model": corpus.MODEL_ID,
        "saved_slots": stage.slot + 1,
        "n_active": stage.slot + 1,
    }
    if config != expected:
        raise ValueError(f"Unexpected slot checkpoint config: {stage}")


def _batches(metrics: dict) -> list[dict]:
    return [
        {
            "row_ids": [metrics["exposures"][i]["row_id"] for i in indices],
            "supervised_tokens": sum(metrics["exposures"][i]["supervised_tokens"] for i in indices),
        }
        for indices in metrics["stats"]["microbatch_indices"]
    ]


def _validate_metrics(
    metrics: dict, assignment: night_zero.Assignment, audit: dict, stage: Stage, slot_seed: int, hp: dict
) -> None:
    night_zero._validate_audit(audit, assignment.rows)
    night_zero.validate_training_metrics(metrics, assignment, audit, slot=stage.slot, slot_seed=slot_seed)
    batches = _batches(metrics)
    if metrics["optimizer_batches"] != batches:
        raise ValueError("Logged optimizer batches differ from the executed microbatches")
    if stage.system == "slot_aux":
        updates = metrics["stats"]["auxiliary_updates"]
        if len(updates) != assignment.steps:
            raise ValueError("Missing auxiliary optimizer updates")
        for batch, update, total in zip(batches, updates, metrics["losses"], strict=True):
            if (
                any(not night_zero._finite(update[key]) for key in ("ce", "js", "total"))
                or update["total"] != total
                or not math.isclose(
                    total, update["ce"] + hp["auxiliary"]["js_weight"] * update["js"], rel_tol=1e-6, abs_tol=1e-7
                )
                or any(
                    update[key] != batch["supervised_tokens"] for key in ("ce_tokens", "js_tokens", "teacher_tokens")
                )
            ):
                raise ValueError("Invalid auxiliary objective or per-batch token budget")
    elif "auxiliary_updates" in metrics["stats"]:
        raise ValueError("Unexpected auxiliary objective in a CE stage")


def _check_teacher_log(
    evidence: list[dict], sources: distill.OriginSources, assignment: night_zero.Assignment, audit: dict, hp: dict
) -> None:
    inputs = set()
    for row, entry, student in zip(assignment.rows, evidence, audit["rows"], strict=True):
        relative = sources.relative_path(row)
        if (
            any(entry[key] != row[key] for key in ("row_id", "source_file", "source_date", "origin_night"))
            or entry["source_path"] != relative
            or entry["source_sha256"] != sources.input_hashes[relative]
            or not entry["excerpt"].strip()
            or not 0 < entry["excerpt_tokens"] <= hp["auxiliary"]["source_window_tokens"]
            or entry["student_length"] != student["length"]
            or entry["student_offset"] != student["offset"]
            or entry["supervised_tokens"] != student["supervised_tokens"]
            or not 0 < entry["teacher_offset"] < entry["teacher_length"] <= hp["max_seq_length"]
            or entry["teacher_length"] - entry["teacher_offset"] != entry["supervised_tokens"]
            or entry["teacher_user_message"] != distill.teacher_user_message(row, entry["excerpt"])
        ):
            raise ValueError(f"Teacher source or completion audit changed: {row['row_id']}")
        inputs.add(relative)
    for relative in sorted(inputs):
        sources.verify_input(relative)


def _configure_slots(model, capacity: int, hp: dict) -> None:
    import mlx.core as mx

    from memo_sleep.memory import slots

    slots.apply_slots(
        model,
        num_slots=capacity,
        rank=hp["rank"],
        alpha=hp["alpha"],
        keys=hp["projections"],
        num_layers=None,
        dtype=mx.float32,
        dropout=hp["dropout"],
        lazy=True,
        base_model=corpus.MODEL_ID,
    )
    actual = Counter(path.rsplit(".", 1)[-1] for path, _ in slots.slot_modules(model))
    expected = Counter({key: len(slots.model_layers(model)) for key in hp["projections"]})
    if actual != expected:
        raise ValueError("Slot configuration is missing a required decoder projection")


def _slot_hash(model, slot: int) -> str:
    import mlx.core as mx

    from memo_sleep.memory import slots

    state = slots.slot_state(model, slot)
    mx.eval(list(state.values()))
    return checkpoints.tensor_payload_hash(state)


def _check_phase(model, slot: int) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from memo_sleep.memory import slots

    modules = slots.slot_modules(model)
    expected = {f"{path}.slots.{slot}.{tensor}" for path, _ in modules for tensor in ("a", "b")}
    actual = dict(tree_flatten(model.trainable_parameters()))
    if (
        actual.keys() != expected
        or any(tensor.dtype != mx.float32 for tensor in actual.values())
        or any(
            (module.n_active, module.train_slot, len(module.slots)) != (slot + 1, slot, slot + 1)
            for _, module in modules
        )
    ):
        raise ValueError(f"Expected only fp32 slot-{slot} tensors to be trainable, with prior slots active")


def _allocate(model, slot: int, seed: int) -> None:
    import mlx.core as mx

    from memo_sleep.memory import slots

    mx.random.seed(seed)
    slots.set_phase(model, slot)
    _check_phase(model, slot)


class Experiment:
    def __init__(self, bundle: night_zero.Bundle, result_root: Path, adapter_root: Path):
        self.bundle = bundle
        self.hp = bundle.manifest["hyperparameters"]
        self.result_root = Path(result_root).resolve() / corpus.RUN_ID
        self.adapter_root = Path(adapter_root).resolve() / corpus.RUN_ID
        self.source_root, self.sources = experiment_source_paths()
        self.verified = {}
        self.model_record = None
        self.facts = None

    def paths(self, stage: Stage) -> tuple[Path, Path]:
        relative = Path(stage.system) / f"night_{stage.night:02d}"
        return self.result_root / relative, self.adapter_root / relative

    def base(self) -> dict:
        if self.model_record is None:
            self.model_record = night_zero.resolve_cached_model(self.bundle.manifest["model"])
        return self.model_record

    def assignment(self, stage: Stage) -> night_zero.Assignment:
        assignment = night_zero.load_stage_assignment(self.bundle, stage.system, stage.night)
        if self.facts is None:
            payload = corpus._verified_payload(self.bundle.path, self.bundle.manifest, "registry.jsonl")
            self.facts = {
                row["fact_id"]: {key: row[key] for key in ("valid_from", "valid_to")}
                for row in corpus._read_rows(payload)
            }
        new, fresh, replay, fresh_steps, sequential_steps, slot_steps = corpus.NIGHT_SCHEDULE[stage.night]
        expected = {
            "fresh": (fresh, 0, fresh_steps),
            "sequential": (new, 0, sequential_steps),
            "slot_ce": (new + replay, replay, slot_steps),
            "slot_aux": (new + replay, replay, slot_steps),
        }
        if (len(assignment.rows), sum(row["replay"] for row in assignment.rows), assignment.steps) != expected[
            stage.system
        ]:
            raise ValueError(f"Assignment differs from the fixed schedule: {stage}")
        for row in assignment.rows:
            old = row["origin_night"] < stage.night
            if (
                not corpus._valid_at(self.facts[row["fact_id"]], stage.night)
                or row["origin_night"] > stage.night
                or (stage.system == "sequential" and old)
                or (stage.peer is not None and row["replay"] != old)
            ):
                raise ValueError(f"Invalid or expired assigned row: {row['row_id']}")
        if sum(row["origin_night"] == stage.night for row in assignment.rows) != new:
            raise ValueError(f"Assignment omitted current rows: {stage}")
        if stage.peer is not None:
            peer = night_zero.load_stage_assignment(self.bundle, stage.peer.system, stage.night)
            if (
                peer.rows != assignment.rows
                or peer.batch_seed != assignment.batch_seed
                or peer.record["sha256"] != assignment.record["sha256"]
                or peer.record["path"] != assignment.record["path"]
            ):
                raise ValueError(f"Slot arm assignments or minibatch seeds diverged: {stage}")
        return assignment

    def seed(self, stage: Stage) -> int:
        return self.hp["new_slot_seed_base"] + stage.night if stage.peer else self.hp["slot_0_seed"]

    def parent(self, stage: Stage) -> tuple[dict, dict | None]:
        if stage.previous is None:
            return {"kind": "base", **self.bundle.manifest["model"]}, None
        previous = self.verify(stage.previous)
        result_dir, _ = self.paths(stage.previous)
        parent = {
            "kind": "checkpoint",
            "run_id": corpus.RUN_ID,
            "system": stage.previous.system,
            "night": stage.previous.night,
            "complete": checkpoints.file_record(result_dir / checkpoints.COMPLETE),
            "slot_tensor_sha256": _hashes(previous["checkpoint"]),
        }
        return parent, previous

    def identity(self, stage: Stage, assignment: night_zero.Assignment, parent: dict) -> dict:
        result_dir, adapter_dir = self.paths(stage)
        return {
            "schema_version": 1,
            "run_id": corpus.RUN_ID,
            "system": stage.system,
            "night": stage.night,
            "reader_system": corpus.READER_SYSTEM,
            "bundle": self.bundle.record,
            "assignment": assignment.record,
            "parent": parent,
            "hyperparameters": self.hp,
            "slot": stage.slot,
            "slot_seed": self.seed(stage),
            "batch_seed": assignment.batch_seed,
            "paths": {"result": str(result_dir), "adapter": str(adapter_dir)},
        }

    def peer_record(self, stage: Stage) -> dict | None:
        if stage.peer is not None:
            result_dir, _ = self.paths(stage.peer)
            if (result_dir / checkpoints.COMPLETE).is_file():
                return self.verify(stage.peer)
        return None

    def verify(self, stage: Stage) -> dict:
        if stage in self.verified:
            return self.verified[stage]
        result_dir, adapter_dir = self.paths(stage)
        if result_dir.is_symlink() or adapter_dir.is_symlink() or not (result_dir / checkpoints.COMPLETE).is_file():
            raise FileNotFoundError(f"Required complete clean stage is missing: {result_dir}")
        if stage.system == _SHARED:
            record = night_zero._validate_completed_night_zero(
                result_dir,
                adapter_dir,
                self.bundle,
                night_zero._night_zero_assignment(self.bundle),
                night_zero._corpus_rows(self.bundle),
            )
            self.model_record = record["model"]
        else:
            assignment = self.assignment(stage)
            parent, _ = self.parent(stage)
            record = checkpoints.read_json(result_dir / checkpoints.COMPLETE)
            self.verify_record(stage, assignment, parent, record)
        self.verified[stage] = record
        try:
            _check_pair(record["initial_tensor_sha256"], self.peer_record(stage))
        except BaseException:
            del self.verified[stage]
            raise
        return record

    def verify_record(self, stage: Stage, assignment: night_zero.Assignment, parent: dict, record: dict) -> None:
        result_dir, adapter_dir = self.paths(stage)
        if any(record[key] != value for key, value in self.identity(stage, assignment, parent).items()):
            raise ValueError(f"Completed stage identity, assignment, or parent lineage changed: {stage}")
        checkpoints.verify_source_snapshot(self.source_root, self.sources, result_dir, record["source"])
        names = ("tokenization", "metrics", "model", "initial_slot")
        if stage.system == "slot_aux":
            names += ("teacher_sources",)
        expected = {name: checkpoints.file_record(result_dir / f"{name}.json") for name in names}
        if record["artifacts"] != expected:
            raise ValueError(f"Stage artifact hash or path changed: {stage}")
        values = {name: checkpoints.read_json(result_dir / f"{name}.json") for name in names}
        if values["model"] != self.base() or record["model"] != values["model"]:
            raise ValueError(f"Stage model fingerprint changed: {stage}")
        initial = record["initial_tensor_sha256"]
        if values["initial_slot"] != {"slot": stage.slot, "tensor_sha256": initial}:
            raise ValueError(f"Stage initial slot metadata changed: {stage}")
        _validate_metrics(values["metrics"], assignment, values["tokenization"], stage, self.seed(stage), self.hp)
        if stage.system == "slot_aux":
            _check_teacher_log(
                values["teacher_sources"], self.origin_sources(), assignment, values["tokenization"], self.hp
            )
        config = checkpoints.verify_checkpoint(adapter_dir, record["checkpoint"], saved_slots=stage.slot + 1)
        _validate_config(config, stage, self.hp)
        _validate_transition(stage, initial, parent.get("slot_tensor_sha256", []), _hashes(record["checkpoint"]))

    def origin_sources(self) -> distill.OriginSources:
        return distill.OriginSources(self.source_root, self.bundle.manifest["input_hashes"])

    def fit(self, stage: Stage, *, resume: bool) -> dict:
        result_dir, adapter_dir = self.paths(stage)
        if checkpoints.reserve_stage(result_dir, adapter_dir, resume=resume):
            return self.verify(stage)
        with checkpoints.stage_log(result_dir):
            try:
                assignment = self.assignment(stage)
                parent, parent_record = self.parent(stage)
                peer = self.peer_record(stage)
                record = self.fit_reserved(stage, assignment, parent, parent_record, peer)
            finally:
                _clear_device()
            print(f"[{stage.system} night {stage.night}] Verified checkpoint at {adapter_dir}", flush=True)
            checkpoints.mark_complete(result_dir, record)
            self.verified[stage] = record
        return record

    def fit_reserved(self, stage, assignment, parent, parent_record, peer) -> dict:
        from memo_sleep.memory import slots, train

        result_dir, adapter_dir = self.paths(stage)
        source = checkpoints.snapshot_sources(self.source_root, self.sources, result_dir)
        model_record = self.base()
        checkpoints.write_json(result_dir / "model.json", model_record)
        model, tokenizer = night_zero.load_cached_model(model_record)
        audit = night_zero.tokenization_audit(tokenizer, assignment.rows)
        checkpoints.write_json(result_dir / "tokenization.json", audit)
        _configure_slots(model, stage.capacity, self.hp)
        if parent_record is not None:
            slots.load_all(model, parent_record["paths"]["adapter"], apply=False)
            expected = parent["slot_tensor_sha256"]
            if [_slot_hash(model, i) for i in range(len(expected))] != expected:
                raise ValueError(f"Loaded slot payloads differ from the verified parent: {stage}")
        slot_seed = self.seed(stage)
        _allocate(model, stage.slot, slot_seed)
        initial = _slot_hash(model, stage.slot)
        _check_pair(initial, peer)
        checkpoints.write_json(result_dir / "initial_slot.json", {"slot": stage.slot, "tensor_sha256": initial})
        hp = self.hp
        options = _fit_options(hp, stage.slot, assignment.steps, assignment.batch_seed, slot_seed)
        print(
            f"[{stage.system} night {stage.night}] Starting {assignment.steps} updates on {len(assignment.rows)} rows",
            flush=True,
        )
        names = ("tokenization", "metrics", "model", "initial_slot")
        if stage.system == "slot_aux":
            sources = self.origin_sources()
            aux = hp["auxiliary"]
            prepared = distill.prepare(
                tokenizer, assignment.rows, sources, cap=hp["max_seq_length"], window=aux["source_window_tokens"]
            )
            checkpoints.write_json(result_dir / "teacher_sources.json", prepared.evidence)
            _check_teacher_log(prepared.evidence, sources, assignment, audit, hp)
            names += ("teacher_sources",)
            losses, stats = distill.fit(model, assignment.rows, prepared, **options, **_aux_options(aux))
        else:
            stats = {}
            losses = train.sft(
                model, tokenizer, assignment.rows, **options, grad_accum=hp["gradient_accumulation_steps"], stats=stats
            )
        _check_phase(model, stage.slot)
        metrics = night_zero.training_metrics(assignment, audit, losses, stats)
        metrics["optimizer_batches"] = _batches(metrics)
        checkpoints.write_json(result_dir / "metrics.json", metrics)
        _validate_metrics(metrics, assignment, audit, stage, slot_seed, hp)
        saved = checkpoints.save_checkpoint(model, adapter_dir, saved_slots=stage.slot + 1)
        _validate_config(checkpoints.read_json(adapter_dir / slots.CONFIG_NAME), stage, hp)
        _validate_transition(stage, initial, parent.get("slot_tensor_sha256", []), _hashes(saved))
        checkpoints.verify_source_snapshot(self.source_root, self.sources, result_dir, source)
        return dict(
            self.identity(stage, assignment, parent),
            model=model_record,
            source=source,
            checkpoint=saved,
            initial_tensor_sha256=initial,
            artifacts={name: checkpoints.file_record(result_dir / f"{name}.json") for name in names},
        )


def _check_pair(initial: str, peer: dict | None) -> None:
    if peer is not None and initial != peer["initial_tensor_sha256"]:
        raise ValueError("The paired slot arms have different new-slot initial payloads")


def _fit_options(hp: dict, slot: int, steps: int, seed: int, slot_seed: int) -> dict:
    return dict(
        slot=slot,
        steps=steps,
        batch_size=hp["batch_size"],
        lr=hp["learning_rate"],
        max_seq_len=hp["max_seq_length"],
        weight_decay=hp["weight_decay"],
        grad_checkpoint=hp["gradient_checkpointing"],
        seed=seed,
        slot_seed=slot_seed,
    )


def _aux_options(aux: dict) -> dict:
    return {key: aux[key] for key in ("js_weight", "temperature", "mixture")}


def run_train(
    bundle_path: Path,
    *,
    result_root: Path = Path("data/results"),
    adapter_root: Path = Path("data/adapters"),
    system: str | None = None,
    night: int | None = None,
    resume: bool = False,
) -> list[dict]:
    """Run selected stages serially. Verify existing parents without fitting them."""
    bundle = night_zero.load_bundle(bundle_path)
    stages = schedule(system, night)
    experiment = Experiment(bundle, result_root, adapter_root)
    records = []
    if stages and stages[0].system == _SHARED:
        shared = stages.pop(0)
        try:
            record = night_zero.run_night_zero(
                bundle_path, result_root=result_root, adapter_root=adapter_root, resume=resume
            )
        finally:
            _clear_device()
        experiment.verified[shared] = record
        experiment.model_record = record["model"]
        records.append(record)
    if stages:
        with checkpoints.reserve_gpu(bundle.path):
            for stage in stages:
                records.append(experiment.fit(stage, resume=resume))
    return records


def _worst_rows(prepared: distill.PreparedAux, batch_size: int) -> list[int]:
    by_teacher = sorted(range(len(prepared.teacher)), key=lambda i: len(prepared.teacher[i][0]), reverse=True)
    if len(by_teacher) < batch_size or batch_size < 3:
        raise ValueError("Insufficient rows for the worst-length technical batch")
    longest_student = max(by_teacher, key=lambda i: len(prepared.student[i][0]))
    longest_gold = max(by_teacher, key=lambda i: len(prepared.student[i][0]) - prepared.student[i][1])
    selected = set(list(dict.fromkeys((by_teacher[0], longest_student, longest_gold, *by_teacher)))[:batch_size])
    return [index for index in by_teacher if index in selected]


def _smoke(experiment: Experiment, result_dir: Path) -> None:
    import mlx.core as mx

    from memo_sleep.memory import slots

    stage = Stage("slot_aux", len(corpus.NIGHT_SCHEDULE) - 1)
    hp = experiment.hp
    aux = hp["auxiliary"]
    assignment = experiment.assignment(stage)
    base = experiment.base()
    print("[aux smoke] Loading the pinned base for a discarded technical fit", flush=True)
    model, tokenizer = night_zero.load_cached_model(base)
    prepared = distill.prepare(
        tokenizer,
        assignment.rows,
        experiment.origin_sources(),
        cap=hp["max_seq_length"],
        window=aux["source_window_tokens"],
    )
    indices = _worst_rows(prepared, hp["batch_size"])
    rows = [assignment.rows[i] for i in indices]
    selected = distill.PreparedAux(
        [prepared.student[i] for i in indices],
        [prepared.teacher[i] for i in indices],
        [prepared.evidence[i] for i in indices],
    )
    audit = night_zero.tokenization_audit(tokenizer, rows)
    batch = night_zero.Assignment(rows, dict(assignment.record, expected_updates=1, expected_rows=len(rows)))
    _configure_slots(model, stage.capacity, hp)
    old_seeds = [hp["slot_0_seed"] + i for i in range(stage.slot)]
    checkpoints.write_json(
        result_dir / "config.json",
        {
            "technical_only": True,
            "bundle": experiment.bundle.record,
            "base_model": base,
            "hyperparameters": hp,
            "assignment": assignment.record,
            "slot": stage.slot,
            "slot_seed": experiment.seed(stage),
            "synthetic_old_slot_seeds": old_seeds,
            "synthetic_old_slot_b_limit": 0.001,
            "rows": selected.evidence,
        },
    )
    for i, seed in enumerate(old_seeds):
        _allocate(model, i, seed)
        for _, module in slots.slot_modules(model):
            slot = module.slots[i]
            slot.b = mx.random.uniform(low=-0.001, high=0.001, shape=slot.b.shape, dtype=mx.float32)
        mx.eval(list(slots.slot_state(model, i).values()))
    before = [_slot_hash(model, i) for i in range(stage.slot)]
    _allocate(model, stage.slot, experiment.seed(stage))
    initial = _slot_hash(model, stage.slot)
    options = _fit_options(hp, stage.slot, 1, batch.batch_seed, experiment.seed(stage))
    losses, stats = distill.fit(model, rows, selected, **options, **_aux_options(aux))
    _check_phase(model, stage.slot)
    after = [_slot_hash(model, i) for i in range(stage.slot + 1)]
    _validate_transition(stage, initial, before, after)
    metrics = night_zero.training_metrics(batch, audit, losses, stats)
    metrics["optimizer_batches"] = _batches(metrics)
    _validate_metrics(metrics, batch, audit, stage, experiment.seed(stage), hp)
    print(
        json.dumps(
            {
                "metrics": metrics,
                "synthetic_before": before,
                "tensor_hashes_after": after,
                "initial_trainable_slot_sha256": initial,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print("[aux smoke] Verified one batch-8 update with seven unchanged synthetic slots", flush=True)


def run_aux_smoke(bundle_path: Path, *, result_root: Path = Path("data/results")) -> Path:
    """Run the discarded one-update auxiliary memory preflight."""
    bundle = night_zero.load_bundle(bundle_path)
    experiment = Experiment(bundle, result_root, Path("data/adapters"))
    result_dir = experiment.result_root / "technical" / "aux-smoke"
    with checkpoints.reserve_gpu(bundle.path):
        result_dir.mkdir(parents=True)
        with checkpoints.stage_log(result_dir):
            try:
                checkpoints.snapshot_sources(experiment.source_root, experiment.sources, result_dir)
                _smoke(experiment, result_dir)
            finally:
                _clear_device()
    return result_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="fit or verify the fixed training stages")
    smoke_parser = commands.add_parser("aux-smoke", help="run the discarded worst-length auxiliary batch")
    for command in (train_parser, smoke_parser):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--result-root", type=Path, default=Path("data/results"))
    train_parser.add_argument("--adapter-root", type=Path, default=Path("data/adapters"))
    train_parser.add_argument("--system", choices=_SYSTEMS)
    train_parser.add_argument("--night", type=int, choices=range(len(corpus.NIGHT_SCHEDULE)))
    train_parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "aux-smoke":
        print(run_aux_smoke(args.bundle, result_root=args.result_root))
    else:
        records = run_train(
            args.bundle,
            result_root=args.result_root,
            adapter_root=args.adapter_root,
            system=args.system,
            night=args.night,
            resume=args.resume,
        )
        print(json.dumps([record["paths"] for record in records], sort_keys=True))


if __name__ == "__main__":
    main()
