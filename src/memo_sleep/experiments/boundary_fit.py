"""Fit matched persistent adapters at the frozen dynamic-document boundaries."""

from __future__ import annotations

import argparse
import fcntl
import gc
import importlib.util
import math
import platform
import tempfile
import time
from pathlib import Path

from memo_sleep.data import corpus
from memo_sleep.evaluation import evaluate
from memo_sleep.experiments import night_zero
from memo_sleep.memory import checkpoints as checks

ROOT = Path("data/results/dynamic-memo-v2/comparison-v1")
WINDOWS = (0, 1, 4, 7)
ARMS = ("fresh", "sleep", "continual")
SETTINGS = {
    "rank": 8,
    "alpha": 16,
    "layers": 8,
    "batch_size": 8,
    "max_seq_len": 512,
    "epochs": 1,
    "lr": 0.0005,
    "js_weight": 0.5,
    "seed": 20261201,
    "teacher": "fixed pre-update persistent and updated wake slots on reference prefixes",
    "gradient_checkpoint": False,
    "compile": False,
}


def read_schedule(path: Path) -> dict:
    rows = checks.read_json(path)
    stages = {stage["night"]: stage for stage in rows["stages"]}
    if len(rows["stages"]) != len(stages) or tuple(stages) != WINDOWS:
        raise ValueError(f"Expected one ordered stage per window {WINDOWS}")
    for night, stage in stages.items():
        for name in ("fresh", "wake", "replay"):
            ids = [row["row_id"] for row in stage[name]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate {name} row at window {night}")
            if any(
                not row["messages"] or row["messages"][-1]["role"] != "assistant" or row["origin_night"] > night
                for row in stage[name]
            ):
                raise ValueError(f"Invalid or future {name} row at window {night}")
        fresh = {row["row_id"]: row for row in stage["fresh"]}
        incremental = stage["wake"] + stage["replay"]
        if not fresh or (night and not stage["wake"]):
            raise ValueError(f"Empty training set at window {night}")
        incremental_ids = [row["row_id"] for row in incremental]
        if len(set(incremental_ids)) != len(incremental_ids):
            raise ValueError(f"Wake and replay overlap at window {night}")
        if any(fresh.get(row["row_id"]) != row for row in incremental):
            raise ValueError(f"An incremental row is missing or different from fresh at window {night}")
    return stages


def _slot_hash(model, index):
    from memo_sleep.memory import slots

    return checks.tensor_payload_hash(slots.slot_state(model, index))


def _replace_slot(model, index, state):
    from memo_sleep.memory import slots

    for path, module in slots.slot_modules(model):
        module.slots[index].a = state[f"{path}.a"]
        module.slots[index].b = state[f"{path}.b"]


def _sft(model, tokenizer, rows, slot, *, order_seed):
    from memo_sleep.memory import train

    started = time.perf_counter()
    stats = {}
    batch_size = SETTINGS["batch_size"]
    losses = train.sft(
        model,
        tokenizer,
        rows,
        slot=slot,
        steps=math.ceil(len(rows) / batch_size),
        batch_size=batch_size,
        lr=SETTINGS["lr"],
        max_seq_len=SETTINGS["max_seq_len"],
        grad_checkpoint=SETTINGS["gradient_checkpoint"],
        compile=SETTINGS["compile"],
        seed=order_seed,
        slot_seed=SETTINGS["seed"],
        stats=stats,
    )
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError("Nonfinite SFT loss")
    if sorted(i for b in stats["microbatch_indices"] for i in b) != list(range(len(rows))):
        raise ValueError("SFT phase did not train on each row exactly once")
    return {
        **stats,
        "seconds": time.perf_counter() - started,
        "losses": losses,
        "row_ids": [row["row_id"] for row in rows],
    }


def _transfer(model, tokenizer, rows, teacher_slot, *, order_seed):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from memo_sleep.memory import distill, slots, train

    started = time.perf_counter()
    dataset = train.prepare_sft_dataset(tokenizer, rows, max_seq_len=SETTINGS["max_seq_len"])
    indices = []
    batches = train.iterate_sft_batches(
        dataset,
        SETTINGS["batch_size"],
        SETTINGS["max_seq_len"],
        seed=order_seed,
        on_batch_indices=indices.append,
    )
    optimizer = optim.AdamW(learning_rate=SETTINGS["lr"], weight_decay=0)

    def objective(student, batch, lengths, targets):
        return distill.loss(
            student,
            batch,
            lengths,
            targets,
            js_weight=SETTINGS["js_weight"],
            temperature=1,
            mixture=0.5,
        )

    value_and_grad = nn.value_and_grad(model, objective)
    losses, supervised, divergences = [], [], []
    tokens = 0
    first_seconds = None
    steps = math.ceil(len(rows) / SETTINGS["batch_size"])
    mx.reset_peak_memory()
    for step in range(steps):
        batch, lengths = next(batches)
        width = max(len(dataset[i][0]) - dataset[i][1] for i in indices[-1])
        student_slot = slots.slot_state(model, 0)
        _replace_slot(model, 0, teacher_slot)
        slots.set_inference(model, 2)
        model.eval()
        try:
            targets, mask = distill.completion_logits(model(batch[:, :-1]), lengths, width)
            targets = mx.stop_gradient(targets)
            teacher_count = mask.sum()
            mx.eval(targets, teacher_count)
        finally:
            _replace_slot(model, 0, student_slot)
            slots.set_phase(model, 0)
            model.train()
        values, gradient = value_and_grad(model, batch, lengths, targets)
        optimizer.update(model, gradient)
        mx.eval(model.parameters(), optimizer.state, values)
        total, ce, js, count, js_count = (value.item() for value in values)
        if not all(math.isfinite(value) for value in (total, ce, js)):
            raise ValueError("Nonfinite transfer loss")
        if not count or count != js_count or count != teacher_count.item():
            raise ValueError("Teacher and student completion masks differ")
        tokens += count
        losses.append(total)
        supervised.append(ce)
        divergences.append(js)
        if step == 0:
            first_seconds = time.perf_counter() - started
        if step == 0 or (step + 1) % 10 == 0:
            print(f"[transfer] {step + 1}/{steps} CE {ce:.4f} JS {js:.4f}", flush=True)
    if sorted(i for b in indices for i in b) != list(range(len(rows))):
        raise ValueError("Transfer phase did not train on each row exactly once")
    model.eval()
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "first_seconds": first_seconds,
        "steps": steps,
        "losses": losses,
        "ce": supervised,
        "js": divergences,
        "tokens": tokens,
        "microbatch_indices": indices,
        "row_ids": [row["row_id"] for row in rows],
        "total_examples_seen": len(rows),
        "peak_gb": mx.get_peak_memory() / 2**30,
    }


def _fit_stage(destination, identity, model_record, stage, parent):
    import mlx.core as mx

    from memo_sleep.memory import slots

    started = time.perf_counter()
    arm, night = identity["arm"], identity["night"]
    model, _ = night_zero.load_cached_model(model_record)
    tokenizer = evaluate._load_tokenizer(model_record)
    mx.random.seed(SETTINGS["seed"])
    slots.apply_slots(
        model,
        num_slots=2,
        rank=SETTINGS["rank"],
        alpha=SETTINGS["alpha"],
        num_layers=SETTINGS["layers"],
        base_model=model_record["id"],
    )
    if parent is not None:
        slots.load_all(model, parent, apply=False)
    slots.set_phase(model, 0)
    initial = _slot_hash(model, 0)
    if parent is not None and initial != identity["parent_tensor_hash"]:
        raise ValueError("Loaded persistent adapter differs from the recorded parent")
    order_seed = SETTINGS["seed"] + night
    phases = {}
    reset = None
    if arm in {"initial", "fresh"}:
        phases["fit"] = _sft(model, tokenizer, stage["fresh"], 0, order_seed=order_seed)
    else:
        updates = stage["wake"] + stage["replay"]
        if arm == "continual":
            phases["fit"] = _sft(model, tokenizer, updates, 0, order_seed=order_seed)
        else:
            teacher_slot = slots.slot_state(model, 0)
            mx.random.seed(order_seed)
            slots.set_phase(model, 1)
            temporary = slots.slot_state(model, 1)
            cold = _slot_hash(model, 1)
            phases["wake"] = _sft(model, tokenizer, stage["wake"], 1, order_seed=order_seed)
            awake = _slot_hash(model, 1)
            if awake == cold or _slot_hash(model, 0) != initial:
                raise ValueError("Wake must update the temporary adapter only")
            phases["transfer"] = _transfer(model, tokenizer, updates, teacher_slot, order_seed=order_seed)
            if _slot_hash(model, 1) != awake:
                raise ValueError("Frozen wake adapter changed during transfer")
            _replace_slot(model, 1, temporary)
            if _slot_hash(model, 1) != cold:
                raise ValueError("Temporary reset failed")
            reset = {"initial": cold, "awake": awake, "restored": cold}
    slots.set_inference(model, 1)
    if _slot_hash(model, 0) == initial:
        raise ValueError("Persistent slot did not update")
    adapter = destination / "adapter"
    adapter.mkdir()
    checkpoint = checks.save_checkpoint(model, adapter, saved_slots=1)
    slots.load_all(model, adapter, apply=False)
    if _slot_hash(model, 0) != checkpoint["slots"]["0"]["tensor_sha256"]:
        raise ValueError("Persistent checkpoint failed to round-trip")
    work_seconds = sum(phase["seconds"] for phase in phases.values())
    return {
        **identity,
        "initial_tensor_hash": initial,
        "checkpoint": checkpoint,
        "phases": phases,
        "temporary_reset": reset,
        "work_seconds": work_seconds,
        "update_seconds": time.perf_counter() - started,
    }


def _run_stage(root, identity, model_record, stage, parent):
    import mlx.core as mx

    name = f"{identity['arm']}-{identity['night']}"
    path = root / name
    if path.exists():
        receipt = checks.read_json(path / "complete.json")
        if any(receipt[field] != value for field, value in identity.items()):
            raise ValueError(f"Existing stage provenance differs: {path}")
    else:
        print(f"Starting {name}", flush=True)
        partial = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
        with checks.stage_log(partial):
            receipt = _fit_stage(partial, identity, model_record, stage, parent)
        checkpoint = receipt["checkpoint"]
        for entry in (checkpoint["config"], *checkpoint["slots"].values()):
            entry["path"] = str(path / "adapter" / Path(entry["path"]).name)
        checks.mark_complete(partial, receipt)
        partial.rename(path)
    checks.verify_checkpoint(path / "adapter", receipt["checkpoint"], saved_slots=1)
    gc.collect()
    mx.clear_cache()
    print(
        f"Verified {name} | update {receipt['update_seconds']:.2f}s | work {receipt['work_seconds']:.2f}s", flush=True
    )
    return path / "adapter", receipt["checkpoint"]["slots"]["0"]["tensor_sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data.json")
    parser.add_argument("--output", type=Path, default=ROOT / "fit")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    data, root = args.data.resolve(), args.output.resolve()
    stages = read_schedule(data)
    if args.validate_only:
        for night, stage in stages.items():
            counts = ", ".join(f"{kind}={len(stage[kind])}" for kind in ("fresh", "wake", "replay"))
            print(f"Verified window {night}: {counts}")
        return

    import mlx.core as mx

    model = night_zero.resolve_cached_model({"id": corpus.MODEL_ID, "revision": corpus.MODEL_REVISION})
    mx.set_default_device(mx.gpu)
    mx.eval(mx.arange(2, stream=mx.gpu))
    shared = {
        "inputs_sha256": checks.file_sha256(data),
        "settings": SETTINGS,
        "hardware": {"system": platform.platform(), "device": mx.device_info()},
        "model": {k: model[k] for k in ("id", "revision", "artifacts")},
        "code": {
            path.name: checks.file_sha256(path)
            for path in (
                Path(__file__),
                *(
                    Path(importlib.util.find_spec(f"memo_sleep.memory.{name}").origin)
                    for name in ("train", "distill", "slots", "batching", "tokenization")
                ),
            )
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate._publish(root / "protocol.json", shared)
        initial = _run_stage(
            root,
            {**shared, "arm": "initial", "night": 0, "parent_tensor_hash": None},
            model,
            stages[0],
            None,
        )
        parents = {"sleep": initial, "continual": initial}
        for night in WINDOWS[1:]:
            for arm in ARMS:
                parent, checksum = parents.get(arm, (None, None))
                adapter = _run_stage(
                    root,
                    {**shared, "arm": arm, "night": night, "parent_tensor_hash": checksum},
                    model,
                    stages[night],
                    parent,
                )
                if arm in parents:
                    parents[arm] = adapter


if __name__ == "__main__":
    main()
