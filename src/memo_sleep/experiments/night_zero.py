"""Fit or verify the clean shared night-0 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from memo_sleep.data import corpus
from memo_sleep.memory import checkpoints as checkpoints
from memo_sleep.memory.tokenization import prepare_sft_dataset

_SOURCE_ROOT = Path(__file__).resolve().parents[3]
_CORE_SOURCE_NAMES = (
    "__init__.py",
    "experiments/night_zero.py",
    "memory/checkpoints.py",
    "data/corpus.py",
    "memory/tokenization.py",
    "memory/batching.py",
    "memory/slots.py",
    "memory/train.py",
    "data/nights.py",
    "data/synth.py",
    "llm.py",
)
_HYPERPARAMETERS = corpus.HYPERPARAMETERS
_NIGHT0_ROWS = 1428
_NIGHT0_UPDATES = 179
_CORPUS_ROWS = 2824
_SLOT_SEED = 20261129
_SHARED_ARMS = ("frozen", "fresh", "sequential", "slot_ce", "slot_aux")
_MODEL_FILES = (
    "*.json",
    "model*.safetensors",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
)


@dataclass(frozen=True)
class Bundle:
    path: Path
    manifest: dict
    record: dict


@dataclass(frozen=True)
class Assignment:
    rows: list[dict]
    record: dict

    @property
    def batch_seed(self) -> int:
        return self.record["batch_order_seed"]

    @property
    def steps(self) -> int:
        return self.record["expected_updates"]


def core_source_paths() -> tuple[Path, tuple[Path, ...]]:
    """Return the root and explicit entry-point dependency files."""
    package = Path(__file__).resolve().parents[1]
    return _SOURCE_ROOT, tuple(package / name for name in _CORE_SOURCE_NAMES)


def load_bundle(path: Path) -> Bundle:
    """Check fixed protocol metadata and every manifest-listed output."""
    path = Path(path).resolve(strict=True)
    manifest_path = path / "manifest.json" if path.is_dir() else path
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    expected = {
        "schema_version": 1,
        "run_id": corpus.RUN_ID,
        "reader_system": corpus.READER_SYSTEM,
        "model": {"id": corpus.MODEL_ID, "revision": corpus.MODEL_REVISION},
        "seed": _SLOT_SEED,
        "hyperparameters": _HYPERPARAMETERS,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected fixed protocol in {manifest_path}")
    if manifest["code_sha256"] != checkpoints.file_sha256(Path(corpus.__file__)):
        raise ValueError("Bundle clean-data source hash changed")
    outputs = manifest["output_hashes"]
    dataset_hash = hashlib.sha256(checkpoints.json_bytes(outputs)).hexdigest()
    if dataset_hash != manifest["dataset_sha256"]:
        raise ValueError("Bundle output inventory hash changed")
    for relative, digest in outputs.items():
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid bundle path: {relative}")
        if checkpoints.file_sha256(manifest_path.parent / relative_path) != digest:
            raise ValueError(f"Bundle output hash changed: {relative}")
    record = {
        "path": str(manifest_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_sha256": dataset_hash,
    }
    return Bundle(manifest_path.parent, manifest, record)


def load_stage_assignment(bundle: Bundle, system: str, night: int) -> Assignment:
    """Load the canonical epoch rows and the hashed batch-order contract."""
    relative = bundle.manifest["assignments"][system][str(night)]
    path = bundle.path / relative
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != bundle.manifest["output_hashes"][relative]:
        raise ValueError(f"Assignment hash changed: {path}")
    data = json.loads(raw)
    rows = corpus.load_assignment(bundle.path, system, night)
    assigned = [{"row_id": row["row_id"], "replay": row["replay"]} for row in rows]
    batch_size = _HYPERPARAMETERS["batch_size"]
    updates = (len(rows) + batch_size - 1) // batch_size
    if (
        data["night"] != night
        or data["batch_order_seed"] != _SLOT_SEED + night
        or data["expected_updates"] != updates
        or data["rows"] != assigned
        or not rows
        or len({row["row_id"] for row in rows}) != len(rows)
        or any(type(row["replay"]) is not bool for row in rows)
    ):
        raise ValueError(f"Invalid assignment metadata: {path}")
    return Assignment(
        rows,
        {
            "path": str(path),
            "sha256": digest,
            "system": system,
            "night": night,
            "batch_order_seed": data["batch_order_seed"],
            "expected_updates": updates,
            "expected_rows": len(rows),
        },
    )


def resolve_cached_model(model_identity: dict) -> dict:
    """Resolve the approved commit offline and fingerprint its model artifacts."""
    from huggingface_hub import snapshot_download

    model_id = corpus.MODEL_ID
    revision = corpus.MODEL_REVISION
    if model_identity != {"id": model_id, "revision": revision}:
        raise ValueError("Unapproved base model or revision")
    path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_files_only=True,
            allow_patterns=_MODEL_FILES,
        )
    )
    path = path.resolve(strict=True)
    if path.name != revision:
        raise ValueError(f"Model snapshot path does not identify pinned revision: {path}")
    if not (path / "config.json").is_file() or not (path / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"Incomplete cached model snapshot: {path}")
    if not (path / "tokenizer.json").is_file() or not any(path.glob("model*.safetensors")):
        raise FileNotFoundError(f"Missing tokenizer or weights in cached model snapshot: {path}")
    artifacts = {}
    for artifact in sorted(path.rglob("*")):
        if artifact.is_file():
            artifacts[artifact.relative_to(path).as_posix()] = dict(
                checkpoints.file_record(artifact),
                resolved_path=str(artifact.resolve(strict=True)),
            )
    return {**model_identity, "path": str(path), "artifacts": artifacts}


def load_cached_model(model_record: dict):
    """Load the resolved local snapshot into MLX-LM without an adapter."""
    from mlx_lm import load

    return load(str(Path(model_record["path"]).resolve(strict=True)))


def _corpus_rows(bundle: Bundle) -> list[dict]:
    rows = []
    for night, schedule in enumerate(corpus.NIGHT_SCHEDULE):
        relative = f"train/night_{night:02d}.jsonl"
        raw = (bundle.path / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != bundle.manifest["output_hashes"][relative]:
            raise ValueError(f"Corpus hash changed: {relative}")
        records = [json.loads(line) for line in raw.splitlines()]
        if len(records) != schedule[0] or any(row["origin_night"] != night for row in records):
            raise ValueError(f"Unexpected canonical corpus rows: {relative}")
        rows.extend(records)
    if len(rows) != _CORPUS_ROWS or len({row["row_id"] for row in rows}) != _CORPUS_ROWS:
        raise ValueError("Unexpected full-corpus row count or duplicate row ID")
    return rows


def tokenization_audit(tokenizer, rows: list[dict]) -> dict:
    """Strictly render the full corpus and record lengths through assistant EOS."""
    reader = {"role": "system", "content": corpus.READER_SYSTEM}
    for row in rows:
        messages = row["messages"]
        if (
            len(messages) != 3
            or messages[0] != reader
            or messages[1].get("role") != "user"
            or messages[2].get("role") != "assistant"
            or "tools" in row
        ):
            raise ValueError(f"Unexpected canonical reader messages: {row['row_id']}")
    cap = _HYPERPARAMETERS["max_seq_length"]
    dataset = prepare_sft_dataset(tokenizer, rows, max_seq_len=cap)
    entries = [
        {
            "row_id": row["row_id"],
            "fact_id": row["fact_id"],
            "origin_night": row["origin_night"],
            "length": len(tokens),
            "offset": offset,
            "supervised_tokens": len(tokens) - offset,
            "eos_ok": tokens[-1] == tokenizer.eos_token_id,
            "prefix_ok": True,
        }
        for row, (tokens, offset) in zip(rows, dataset, strict=True)
    ]
    return {
        "rows": entries,
        "row_count": len(entries),
        "max_seq_length": cap,
        "eos_token_id": int(tokenizer.eos_token_id),
        "max_observed_length": max(row["length"] for row in entries),
        "total_supervised_tokens": sum(row["supervised_tokens"] for row in entries),
    }


def _validate_audit(audit: dict, rows: list[dict]) -> None:
    entries = audit["rows"]
    cap = _HYPERPARAMETERS["max_seq_length"]
    if (
        audit["row_count"] != len(rows)
        or len(entries) != len(rows)
        or audit["max_seq_length"] != cap
        or type(audit["eos_token_id"]) is not int
        or audit["eos_token_id"] < 0
    ):
        raise ValueError("Incomplete tokenization audit")
    for entry, row in zip(entries, rows, strict=True):
        length, offset = entry["length"], entry["offset"]
        if (
            any(entry[key] != row[key] for key in ("row_id", "fact_id", "origin_night"))
            or type(length) is not int
            or type(offset) is not int
            or not 0 < offset < length <= cap
            or entry["supervised_tokens"] != length - offset
            or length - offset < 2
            or entry["eos_ok"] is not True
            or entry["prefix_ok"] is not True
        ):
            raise ValueError(f"Invalid tokenization audit for {row['row_id']}")
    if audit["max_observed_length"] != max(row["length"] for row in entries) or audit["total_supervised_tokens"] != sum(
        row["supervised_tokens"] for row in entries
    ):
        raise ValueError("Invalid corpus tokenization totals")


def _exposures(rows: list[dict], token_rows: dict, counts: list[int]) -> list[dict]:
    entries = []
    for index, (row, count) in enumerate(zip(rows, counts, strict=True)):
        tokens = token_rows[row["row_id"]]
        entries.append(
            {
                "index": index,
                "row_id": row["row_id"],
                "fact_id": row["fact_id"],
                "origin_night": row["origin_night"],
                "replay": row["replay"],
                "count": count,
                "token_length": tokens["length"],
                "supervised_tokens": tokens["supervised_tokens"],
            }
        )
    return entries


def training_metrics(assignment: Assignment, audit: dict, losses: list[float], stats: dict) -> dict:
    """Attach canonical row IDs, replay flags and token lengths to live SFT stats."""
    token_rows = {row["row_id"]: row for row in audit["rows"]}
    counts = [entry["count"] for entry in stats["example_exposures"]]
    if stats["example_exposures"] != [
        {"index": index, "fact_id": row["fact_id"], "count": count}
        for index, (row, count) in enumerate(zip(assignment.rows, counts, strict=True))
    ]:
        raise ValueError("SFT example exposure accounting differs from the assignment")
    return {
        "losses": losses,
        "stats": stats,
        "wall_seconds": stats["steps"] * stats["sec_per_step"],
        "exposures": _exposures(assignment.rows, token_rows, counts),
    }


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_training_metrics(
    metrics: dict,
    assignment: Assignment,
    audit: dict,
    *,
    slot: int,
    slot_seed: int,
) -> None:
    """Require the exact fixed epoch, finite metrics, and one exposure per row."""
    stats = metrics["stats"]
    losses = metrics["losses"]
    if len(losses) != assignment.steps or any(not _finite(loss) for loss in losses):
        raise ValueError("Missing or nonfinite optimizer losses")
    for key in ("sec_per_step", "sec_per_step_steady", "tok_per_sec", "peak_gb"):
        if not _finite(stats[key]) or stats[key] <= 0:
            raise ValueError(f"Missing or invalid SFT statistic: {key}")
    batch_size = min(_HYPERPARAMETERS["batch_size"], len(assignment.rows))
    expected_stats = {
        "steps": assignment.steps,
        "batch_size": batch_size,
        "slot": slot,
        "batch_seed": assignment.batch_seed,
        "slot_seed": slot_seed,
        "total_examples_seen": len(assignment.rows),
    }
    if (
        any(stats[key] != value for key, value in expected_stats.items())
        or type(stats["trainable"]) is not int
        or stats["trainable"] <= 0
        or not _finite(metrics["wall_seconds"])
        or metrics["wall_seconds"] != assignment.steps * stats["sec_per_step"]
    ):
        raise ValueError("SFT totals or seeds differ from the assignment")
    token_rows = {row["row_id"]: row for row in audit["rows"]}
    expected_exposures = _exposures(assignment.rows, token_rows, [1] * len(assignment.rows))
    if metrics["exposures"] != expected_exposures or stats["example_exposures"] != [
        {key: entry[key] for key in ("index", "fact_id", "count")} for entry in expected_exposures
    ]:
        raise ValueError("Missing, extra or invalid row exposure")
    if stats["tokens"] != sum(entry["supervised_tokens"] for entry in expected_exposures):
        raise ValueError("Supervised token count differs from exact row exposures")
    indices = sorted(range(len(expected_exposures)), key=lambda index: expected_exposures[index]["token_length"])
    groups = [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]
    order = random.Random(assignment.batch_seed).sample(range(len(groups)), len(groups))
    batches = [groups[index] for index in order]
    if stats["microbatch_indices"] != batches or stats["microbatch_sizes"] != [len(batch) for batch in batches]:
        raise ValueError("Actual microbatch order differs from the assigned epoch")


def _night_zero_assignment(bundle: Bundle) -> Assignment:
    assignment = load_stage_assignment(bundle, "shared", 0)
    if (
        len(assignment.rows) != _NIGHT0_ROWS
        or assignment.steps != _NIGHT0_UPDATES
        or any(row["origin_night"] != 0 or row["replay"] for row in assignment.rows)
    ):
        raise ValueError("Unexpected shared night-0 row count, replay or update schedule")
    relative = bundle.manifest["assignments"]["shared"]["0"]
    if any(bundle.manifest["assignments"][arm]["0"] != relative for arm in _SHARED_ARMS if arm != "frozen"):
        raise ValueError("Night-0 training arms do not share one assignment")
    return assignment


def _night_zero_identity(bundle: Bundle, assignment: Assignment, result_dir: Path, adapter_dir: Path) -> dict:
    return {
        "schema_version": 1,
        "run_id": corpus.RUN_ID,
        "system": "shared",
        "night": 0,
        "aliases": list(_SHARED_ARMS),
        "reader_system": corpus.READER_SYSTEM,
        "bundle": bundle.record,
        "assignment": assignment.record,
        "parent": {"kind": "base", **bundle.manifest["model"]},
        "hyperparameters": _HYPERPARAMETERS,
        "slot": 0,
        "slot_seed": _SLOT_SEED,
        "batch_seed": assignment.batch_seed,
        "paths": {"result": str(result_dir), "adapter": str(adapter_dir)},
    }


def _check_night_zero_config(config: dict) -> None:
    expected = {
        "num_slots": 1,
        "rank": 64,
        "alpha": 128,
        "keys": _HYPERPARAMETERS["projections"],
        "num_layers": None,
        "dropout": 0,
        "dtype": "float32",
        "base_model": corpus.MODEL_ID,
        "saved_slots": 1,
        "n_active": 1,
    }
    if config != expected:
        raise ValueError("Unexpected shared night-0 slot configuration")


def _validate_completed_night_zero(
    result_dir: Path,
    adapter_dir: Path,
    bundle: Bundle,
    assignment: Assignment,
    corpus: list[dict],
) -> dict:
    record = checkpoints.read_json(result_dir / checkpoints.COMPLETE)
    identity = _night_zero_identity(bundle, assignment, result_dir, adapter_dir)
    if any(record[key] != value for key, value in identity.items()):
        raise ValueError("Completed stage manifest, assignment, or lineage changed")
    source_root, source_paths = core_source_paths()
    checkpoints.verify_source_snapshot(source_root, source_paths, result_dir, record["source"])
    for name in ("tokenization", "metrics", "model", "initial_slot"):
        saved = record["artifacts"][name]
        if checkpoints.file_record(result_dir / f"{name}.json") != saved:
            raise ValueError(f"Completed stage {name} hash or path changed")
    audit = checkpoints.read_json(result_dir / "tokenization.json")
    _validate_audit(audit, corpus)
    metrics = checkpoints.read_json(result_dir / "metrics.json")
    validate_training_metrics(metrics, assignment, audit, slot=0, slot_seed=_SLOT_SEED)
    _check_night_zero_config(checkpoints.verify_checkpoint(adapter_dir, record["checkpoint"], saved_slots=1))
    initial_digest = record["initial_tensor_sha256"]
    if len(initial_digest) != 64 or any(char not in "0123456789abcdef" for char in initial_digest):
        raise ValueError("Invalid initial slot payload hash")
    if checkpoints.read_json(result_dir / "initial_slot.json") != {"slot": 0, "tensor_sha256": initial_digest}:
        raise ValueError("Initial slot metadata differs from the stage record")
    model = resolve_cached_model(bundle.manifest["model"])
    if record["model"] != model or checkpoints.read_json(result_dir / "model.json") != model:
        raise ValueError("Completed stage model snapshot hash or path changed")
    return record


def _train_night_zero(
    result_dir: Path,
    adapter_dir: Path,
    bundle: Bundle,
    assignment: Assignment,
    corpus: list[dict],
) -> dict:
    source_root, source_paths = core_source_paths()
    source = checkpoints.snapshot_sources(source_root, source_paths, result_dir)

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from memo_sleep.memory import slots, train

    print("[shared night 0] Resolving and hashing cached base model", flush=True)
    model_record = resolve_cached_model(bundle.manifest["model"])
    checkpoints.write_json(result_dir / "model.json", model_record)
    model, tokenizer = load_cached_model(model_record)
    print(f"[shared night 0] Checking tokenization of {len(corpus):,} rows", flush=True)
    audit = tokenization_audit(tokenizer, corpus)
    _validate_audit(audit, corpus)
    audit_path = result_dir / "tokenization.json"
    checkpoints.write_json(audit_path, audit)

    hp = _HYPERPARAMETERS
    slots.apply_slots(
        model,
        num_slots=1,
        rank=hp["rank"],
        alpha=hp["alpha"],
        keys=slots.ALL_KEYS,
        num_layers=None,
        dtype=mx.float32,
        dropout=hp["dropout"],
        lazy=True,
        base_model=corpus.MODEL_ID,
    )
    mx.random.seed(_SLOT_SEED)
    slots.set_phase(model, 0)
    modules = slots.slot_modules(model)
    projections = Counter(path.rsplit(".", 1)[-1] for path, _ in modules)
    if projections != Counter({key: len(slots.model_layers(model)) for key in slots.ALL_KEYS}):
        raise ValueError("Slot configuration is missing a required decoder projection")
    expected_trainable = {f"{path}.slots.0.{tensor}" for path, _ in modules for tensor in ("a", "b")}
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if trainable.keys() != expected_trainable or any(tensor.dtype != mx.float32 for tensor in trainable.values()):
        raise ValueError("Expected only fp32 slot-0 tensors to be trainable")
    state = slots.slot_state(model, 0)
    mx.eval(list(state.values()))
    initial_hash = checkpoints.tensor_payload_hash(state)
    checkpoints.write_json(result_dir / "initial_slot.json", {"slot": 0, "tensor_sha256": initial_hash})
    del state, trainable

    print(f"[shared night 0] Starting {assignment.steps} updates", flush=True)
    stats = {}
    losses = train.sft(
        model,
        tokenizer,
        assignment.rows,
        steps=assignment.steps,
        batch_size=hp["batch_size"],
        lr=hp["learning_rate"],
        max_seq_len=hp["max_seq_length"],
        grad_accum=hp["gradient_accumulation_steps"],
        log_every=10,
        weight_decay=hp["weight_decay"],
        grad_checkpoint=hp["gradient_checkpointing"],
        seed=assignment.batch_seed,
        slot_seed=_SLOT_SEED,
        stats=stats,
    )
    metrics_path = result_dir / "metrics.json"
    metrics = training_metrics(assignment, audit, losses, stats)
    checkpoints.write_json(metrics_path, metrics)
    validate_training_metrics(metrics, assignment, audit, slot=0, slot_seed=_SLOT_SEED)
    checkpoint = checkpoints.save_checkpoint(model, adapter_dir, saved_slots=1)
    _check_night_zero_config(checkpoints.read_json(adapter_dir / slots.CONFIG_NAME))
    checkpoints.verify_source_snapshot(source_root, source_paths, result_dir, source)
    record = _night_zero_identity(bundle, assignment, result_dir, adapter_dir)
    record.update(
        model=model_record,
        source=source,
        initial_tensor_sha256=initial_hash,
        checkpoint=checkpoint,
        artifacts={
            name: checkpoints.file_record(result_dir / f"{name}.json")
            for name in ("tokenization", "metrics", "model", "initial_slot")
        },
    )
    return record


def run_night_zero(
    bundle_path: Path,
    *,
    result_root: Path = Path("data/results"),
    adapter_root: Path = Path("data/adapters"),
    resume: bool = False,
) -> dict:
    """Train the once-only shared stage or verify its completed artifacts."""
    bundle = load_bundle(bundle_path)
    result_dir = Path(result_root).resolve() / corpus.RUN_ID / "shared" / "night_00"
    adapter_dir = Path(adapter_root).resolve() / corpus.RUN_ID / "shared" / "night_00"
    with checkpoints.reserve_gpu(bundle.path):
        completed = checkpoints.reserve_stage(result_dir, adapter_dir, resume=resume)
        if completed:
            assignment, corpus_rows = _night_zero_assignment(bundle), _corpus_rows(bundle)
            return _validate_completed_night_zero(result_dir, adapter_dir, bundle, assignment, corpus_rows)
        with checkpoints.stage_log(result_dir):
            assignment = _night_zero_assignment(bundle)
            corpus_rows = _corpus_rows(bundle)
            if assignment.rows != [dict(row, replay=False) for row in corpus_rows[:_NIGHT0_ROWS]]:
                raise ValueError("Shared assignment does not match the full night-0 canonical rows")
            record = _train_night_zero(result_dir, adapter_dir, bundle, assignment, corpus_rows)
            print(f"[shared night 0] Verified checkpoint at {adapter_dir}", flush=True)
        checkpoints.mark_complete(result_dir, record)
        return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    night_zero = stages.add_parser("night_zero", help="fit or verify the shared checkpoint")
    night_zero.add_argument("--bundle", type=Path, required=True)
    night_zero.add_argument("--result-root", type=Path, default=Path("data/results"))
    night_zero.add_argument("--adapter-root", type=Path, default=Path("data/adapters"))
    night_zero.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    record = run_night_zero(
        args.bundle, result_root=args.result_root, adapter_root=args.adapter_root, resume=args.resume
    )
    print(json.dumps(record["paths"], sort_keys=True))


if __name__ == "__main__":
    main()
