"""Check the two-slot wake, transfer and reset mechanics on a fixed workload."""

from __future__ import annotations

import gc
import json
import math
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from memo_sleep.evaluation import evaluate
from memo_sleep.experiments import night_zero
from memo_sleep.memory import checkpoints, distill, slots, train


def cycle(model, batch, lengths, width, *, seed) -> dict:
    # Use reference prefixes for this technical check. The experiment will test rollouts.
    mx.reset_peak_memory()
    started = time.perf_counter()
    slots.set_phase(model, 1)
    model.train()
    mx.random.seed(seed)
    for _, module in slots.slot_modules(model):
        old = module.slots[1]
        reset = slots.LoRASlot(module.input_dims, module.output_dims, module.rank, old.a.dtype)
        old.a, old.b = reset.a, reset.b
    persistent = slots.slot_state(model, 0)
    temporary = slots.slot_state(model, 1)
    if not all((value == 0).all().item() for key, value in temporary.items() if key.endswith(".b")):
        raise ValueError("Wake requires a reset temporary slot")

    def step(loss, *args):
        optimizer = optim.AdamW(learning_rate=0.001, weight_decay=0)
        values, gradients = nn.value_and_grad(model, loss)(model, *args)
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), values)
        return values

    wake, _ = step(train.sft_loss, batch, lengths)
    slots.set_inference(model, 2)
    model.eval()
    teacher, mask = distill.completion_logits(model(batch[:, :-1]), lengths, width)
    teacher = mx.stop_gradient(teacher)
    mx.eval(teacher, mask)

    def unchanged(before, index):
        after = slots.slot_state(model, index)
        return all(mx.array_equal(before[key], after[key]).item() for key in before)

    if not unchanged(persistent, 0) or unchanged(temporary, 1):
        raise ValueError("Wake must update only the temporary slot")
    awake = slots.slot_state(model, 1)
    slots.set_phase(model, 0)
    model.train()
    preview, _ = distill.completion_logits(model(batch[:, :-1]), lengths, width)
    if mx.array_equal(preview, teacher).item():
        raise ValueError("Wake produced no change in teacher completion logits")

    def transfer(student, tokens, bounds):
        return distill.loss(student, tokens, bounds, teacher, js_weight=0.1, temperature=1, mixture=0.5)

    total, supervised, divergence, _, _ = step(transfer, batch, lengths)
    if unchanged(persistent, 0) or not unchanged(awake, 1):
        raise ValueError("Transfer must update only the persistent slot")
    slots.set_inference(model, 1)
    model.eval()
    for path, module in slots.slot_modules(model):
        module.slots[1].a = temporary[f"{path}.a"]
        module.slots[1].b = temporary[f"{path}.b"]
    if not unchanged(temporary, 1):
        raise ValueError("Temporary slot reset did not restore the initial tensors")
    scores = [wake.item(), total.item(), supervised.item(), divergence.item()]
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Wake and transfer losses must be finite")
    return {
        "wake_ce": scores[0],
        "transfer_loss": scores[1],
        "transfer_ce": scores[2],
        "transfer_js": scores[3],
        "seconds": time.perf_counter() - started,
        "peak_gib": mx.get_peak_memory() / 2**30,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="A previously verified local Qwen MLX snapshot")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.eval(mx.arange(2, stream=mx.gpu))
    if args.snapshot:
        record = {"path": str(args.snapshot)}
    else:
        bundle = night_zero.load_bundle(Path("data/runs/clean-fixed-v1"))
        record = night_zero.resolve_cached_model(bundle.manifest["model"])
    model, _ = night_zero.load_cached_model(record)
    tokenizer = evaluate._load_tokenizer(record)
    mx.random.seed(2201)
    slots.apply_slots(model, num_slots=2, rank=8, alpha=16, num_layers=8)
    slots.set_phase(model, 0)
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Where do I start a deployment in this fixture?"},
                {"role": "assistant", "content": "Select " + button + "."},
            ],
        }
        for button in ("BETA_LAUNCH", "GAMMA_START")
    ]
    prepared = train.prepare_sft_dataset(tokenizer, rows, max_seq_len=128)

    def run_example(reader, index):
        example = prepared[index]
        batch, lengths = next(train.iterate_sft_batches([example], 1, 128))
        return cycle(reader, batch, lengths, len(example[0]) - example[1], seed=2202 + index)

    with tempfile.TemporaryDirectory() as folder:
        first, uninterrupted, resumed = [Path(folder) / name for name in ("first", "full", "resumed")]
        results = [run_example(model, 0)]
        slots.save_all(model, first, n_slots=1)
        batch, _ = next(train.iterate_sft_batches([prepared[0]], 1, 128))
        first_logits = model(batch[:, :-1])
        mx.eval(first_logits)
        results.append(run_example(model, 1))
        slots.save_all(model, uninterrupted, n_slots=1)
        del model
        gc.collect()
        mx.clear_cache()
        reloaded, _ = night_zero.load_cached_model(record)
        config = slots.load_all(reloaded, first)
        reloaded.eval()
        if (
            config["n_active"] != 1
            or (first / "slot_01.safetensors").exists()
            or not mx.allclose(
                reloaded(batch[:, :-1]),
                first_logits,
                atol=1e-4,
                rtol=1e-4,
            ).item()
        ):
            raise ValueError("Persistent-only checkpoint failed the reload check")
        resumed_stats = run_example(reloaded, 1)
        slots.save_all(reloaded, resumed, n_slots=1)
        if checkpoints.safetensors_payload_hash(
            uninterrupted / "slot_00.safetensors",
        ) != checkpoints.safetensors_payload_hash(resumed / "slot_00.safetensors"):
            raise ValueError("Resumed and uninterrupted persistent tensors differ")
    print(
        json.dumps(
            {
                "cycles": results,
                "resumed_cycle": resumed_stats,
                "persistent_reload_verified": True,
                "resume_tensor_hash_match": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
