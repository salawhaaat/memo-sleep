"""Completion-only SFT of one LoRA slot and batched answer generation."""

from __future__ import annotations

import contextlib
import math
import re
import time
from functools import partial
from numbers import Integral

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
from mlx_lm.generate import batch_generate

from memo_sleep.memory.batching import iterate_sft_batches
from memo_sleep.memory.slots import model_layers, set_inference, set_phase, slot_modules, trainable_param_count
from memo_sleep.memory.tokenization import generation_prefix, prepare_sft_dataset

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@contextlib.contextmanager
def _grad_checkpoint(model, enabled: bool):
    """Like mlx_lm's ``grad_checkpoint`` but restores the class ``__call__`` afterwards."""
    if not enabled:
        yield
        return
    layers = model_layers(model)
    if not layers:
        raise ValueError("model has no decoder layers")
    cls = type(layers[0])
    orig = cls.__call__

    def checkpointed(layer, *args, **kwargs):
        def inner(params, *args, **kwargs):
            layer.update(params)
            return orig(layer, *args, **kwargs)

        return mx.checkpoint(inner)(layer.trainable_parameters(), *args, **kwargs)

    cls.__call__ = checkpointed
    try:
        yield
    finally:
        cls.__call__ = orig


def _active_slot(model) -> int:
    mods = slot_modules(model)
    if not mods:
        raise ValueError("model has no slots; call apply_slots first")
    return mods[0][1].train_slot


def completion_mask(lengths, target_length: int):
    """Mask shifted targets by each row's [assistant offset, exclusive end)."""
    positions = mx.arange(1, target_length + 1)
    return (positions >= lengths[:, 0:1]) & (positions < lengths[:, 1:2])


def sft_loss_from_logits(logits, batch, lengths):
    """Return mean CE and token count for logits from ``model(batch[:, :-1])``."""
    targets = batch[:, 1:]
    mask = completion_mask(lengths, targets.shape[1])
    token_loss = nn.losses.cross_entropy(logits, targets).astype(mx.float32)
    ntoks = mask.sum()
    return mx.where(mask, token_loss, 0).sum() / ntoks, ntoks


def sft_loss(model, batch, lengths):
    return sft_loss_from_logits(model(batch[:, :-1]), batch, lengths)


def sft(
    model,
    tokenizer,
    records: list[dict],
    *,
    slot: int | None = None,
    steps: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4,
    max_seq_len: int = 1024,
    grad_accum: int = 1,
    log_every: int = 10,
    weight_decay: float = 0.0,
    warmup: int = 0,
    grad_checkpoint: bool = True,
    seed: int = 0,
    slot_seed: int = 0,
    compile: bool = True,
    stats: dict | None = None,
    verbose: bool = True,
) -> list[float]:
    """Train slot ``slot`` (default: whatever ``set_phase`` selected) on chat records
    ``{"messages": [...]}``; loss only on the last assistant message. Returns the
    per-step losses. ``seed`` controls the batch order and ``slot_seed`` controls
    the MLX RNG, including lazy slot initialization within this function."""
    for name, value in (
        ("steps", steps),
        ("batch_size", batch_size),
        ("grad_accum", grad_accum),
        ("max_seq_len", max_seq_len),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    ds = prepare_sft_dataset(tokenizer, records, max_seq_len=max_seq_len)

    mx.random.seed(slot_seed)
    if slot is not None:
        set_phase(model, slot)
    slot = _active_slot(model)
    if slot < 0:
        raise ValueError("no trainable slot; call set_phase(model, n) or pass slot=")
    n_train = trainable_param_count(model)

    bs = min(batch_size, len(ds))
    exposures = [0] * len(records)
    microbatch_indices = []

    def record_exposure(indices):
        microbatch_indices.append(indices)
        for index in indices:
            exposures[index] += 1

    batches = iterate_sft_batches(
        ds,
        bs,
        max_seq_len,
        seed=seed,
        on_batch_indices=record_exposure,
    )

    sched = (
        optim.join_schedules([optim.linear_schedule(0.0, lr, warmup), optim.constant_schedule(lr)], [warmup])
        if warmup
        else lr
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=weight_decay)

    loss_vg = nn.value_and_grad(model, sft_loss)
    state = [model.state, opt.state, mx.random.state]

    def _step(batch, lengths, prev_grad, do_update):
        (lv, toks), grad = loss_vg(model, batch, lengths)
        if prev_grad is not None:
            grad = tree_map(lambda a, b: a + b, grad, prev_grad)
        if do_update:
            if grad_accum > 1:
                grad = tree_map(lambda g: g / grad_accum, grad)
            opt.update(model, grad)
            grad = None
        return lv, toks, grad

    step = partial(mx.compile, inputs=state, outputs=state)(_step) if compile else _step

    model.train()
    losses, ntoks_total = [], 0
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    t_first = None
    grad = None
    try:
        with _grad_checkpoint(model, grad_checkpoint):
            for it in range(1, steps * grad_accum + 1):
                batch, lengths = next(batches)
                do_update = it % grad_accum == 0
                lv, toks, grad = step(batch, lengths, grad, do_update)
                mx.eval(state, lv, toks, grad)
                ntoks_total += toks.item()
                if do_update:
                    losses.append(lv.item())
                    s = it // grad_accum
                    if s == 1:
                        t_first = time.perf_counter()
                    if verbose and (s % log_every == 0 or s == 1):
                        el = time.perf_counter() - t0
                        print(
                            f"[sft slot {slot}] step {s}/{steps} loss {losses[-1]:.4f} "
                            f"| {el / s:.2f}s/step | {ntoks_total / el:.0f} tok/s "
                            f"| peak {mx.get_peak_memory() / 2**30:.2f} GB",
                            flush=True,
                        )
    finally:
        model.eval()
    el = time.perf_counter() - t0
    if stats is not None:
        steady = (time.perf_counter() - t_first) / max(steps - 1, 1) if t_first else el
        stats.update(
            dict(
                slot=slot,
                steps=steps,
                batch_size=bs,
                trainable=n_train,
                sec_per_step=el / steps,
                sec_per_step_steady=steady,
                tokens=ntoks_total,
                tok_per_sec=ntoks_total / el,
                peak_gb=mx.get_peak_memory() / 2**30,
                batch_seed=seed,
                slot_seed=slot_seed,
                microbatch_indices=microbatch_indices,
                microbatch_sizes=[len(indices) for indices in microbatch_indices],
                total_examples_seen=sum(exposures),
                example_exposures=[
                    {"index": i, "fact_id": record.get("fact_id"), "count": exposures[i]}
                    for i, record in enumerate(records)
                ],
            )
        )
    return losses


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    if "</think>" in text:  # dangling close tag
        text = text.split("</think>", 1)[1]
    return text.strip()


def generate_answers(
    model,
    tokenizer,
    questions: list,
    max_tokens: int = 128,
    temp: float = 0.0,
    batch_size: int = 16,
    system: str | None = None,
) -> list[str]:
    """Answer ``questions`` (str, or a list of chat messages) with mlx_lm's
    ``batch_generate``. Greedy when ``temp == 0``. Strips <think> blocks."""
    from mlx_lm.sample_utils import make_sampler

    model.eval()
    prompts = []
    for q in questions:
        msgs = q if isinstance(q, list) else [{"role": "user", "content": q}]
        if system and msgs[0].get("role") != "system":
            msgs = [{"role": "system", "content": system}] + msgs
        prompts.append(generation_prefix(tokenizer, msgs))
    sampler = make_sampler(temp=temp)
    out = []
    for i in range(0, len(prompts), batch_size):
        r = batch_generate(model, tokenizer, prompts[i : i + batch_size], max_tokens=max_tokens, sampler=sampler)
        out.extend(strip_think(t) for t in r.texts)
    return out


def distill_logits_loss(
    student_logits,
    teacher_logits,
    token_mask,
    *,
    temperature: float = 1.0,
    kind: str = "generalized_js",
    mixture: float = 0.5,
):
    """Compute masked generalized-JS or reverse-KL loss on aligned token logits."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if kind not in {"generalized_js", "reverse_kl"}:
        raise ValueError("kind must be 'generalized_js' or 'reverse_kl'")
    if not 0 < mixture < 1:
        raise ValueError("mixture must be between 0 and 1")
    teacher_logits = mx.stop_gradient(teacher_logits)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"teacher logits must be aligned to student logits: {teacher_logits.shape} != {student_logits.shape}"
        )

    log_student = nn.log_softmax(student_logits.astype(mx.float32) / temperature, axis=-1)
    log_teacher = nn.log_softmax(teacher_logits.astype(mx.float32) / temperature, axis=-1)
    student_prob = mx.exp(log_student)
    teacher_prob = mx.exp(log_teacher)
    if kind == "generalized_js":
        log_mixture = mx.logaddexp(
            log_student + math.log(mixture),
            log_teacher + math.log1p(-mixture),
        )
        token_loss = mixture * (student_prob * (log_student - log_mixture)).sum(axis=-1) + (1 - mixture) * (
            teacher_prob * (log_teacher - log_mixture)
        ).sum(axis=-1)
    else:
        token_loss = (student_prob * (log_student - log_teacher)).sum(axis=-1)

    mask = token_mask.astype(token_loss.dtype)
    if mask.shape != token_loss.shape:
        raise ValueError(f"token mask must match logits without vocab dimension: {mask.shape} != {token_loss.shape}")
    ntoks = mask.sum()
    loss = (token_loss * mask).sum() / ntoks * (temperature**2)
    return loss, ntoks


def distill_loss(
    student,
    teacher_logits_fn,
    batch,
    lengths,
    *,
    temperature: float = 1.0,
    kind: str = "generalized_js",
    mixture: float = 0.5,
):
    """Distill aligned teacher/student token distributions on assistant tokens.

    The caller supplies teacher logits aligned with the student's token positions.
    This supports context-conditioned teacher prompts and student-only prompts while
    preserving the legacy MLX-LM mask used in the historical distillation runs.
    """
    targets = batch[:, 1:]
    student_logits = student(batch[:, :-1])
    teacher_logits = mx.stop_gradient(teacher_logits_fn(batch, lengths))
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"teacher logits must be aligned to student logits: {teacher_logits.shape} != {student_logits.shape}"
        )
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    return distill_logits_loss(
        student_logits,
        teacher_logits,
        mask,
        temperature=temperature,
        kind=kind,
        mixture=mixture,
    )


__all__ = [
    "sft",
    "sft_loss",
    "sft_loss_from_logits",
    "completion_mask",
    "generate_answers",
    "strip_think",
    "distill_loss",
    "distill_logits_loss",
    "set_inference",
]
