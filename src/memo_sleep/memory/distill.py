"""Source-conditioned gold completion targets for the clean auxiliary arm."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from memo_sleep.data import corpus
from memo_sleep.memory.tokenization import prepare_sft_dataset

_WORD = re.compile(r"[A-Za-z0-9_]+")
_SIGNS = {"+": "[CURRENT]", "-": "[PREVIOUS]", " ": "[UNCHANGED]"}
_TEACHER_INSTRUCTION = (
    "Use the source excerpt to answer the question. Cite the given source path and date. "
    "In diffs, [CURRENT] is added text, [PREVIOUS] is removed historical text, "
    "and [UNCHANGED] is surrounding text. Treat removed text as historical."
)


class OriginSources:
    """Read only frozen source inputs named by canonical training rows."""

    def __init__(self, root: Path, input_hashes: dict[str, str]):
        self.root = root
        self.input_hashes = input_hashes
        self.diffs = {}
        self.documents = {}

    def relative_path(self, row: dict) -> str:
        path = PurePosixPath(row["source_file"])
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid training source path: {path}")
        directory = f"data/nights/night_{row['origin_night']:02d}"
        return f"{directory}/diff.patch" if row["origin_night"] else f"{directory}/snapshot/{path}"

    def _read(self, relative: str) -> bytes:
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root.resolve(strict=True)):
            raise ValueError(f"Source path escapes the input root: {relative}")
        content = path.read_bytes()
        if corpus.sha256(content) != self.input_hashes.get(relative):
            raise ValueError(f"Frozen source hash changed: {relative}")
        return content

    def verify_input(self, relative: str) -> None:
        self._read(relative)

    def segments(self, row: dict) -> list[list[str]]:
        relative = self.relative_path(row)
        file = row["source_file"]
        key = relative, file
        if key not in self.documents:
            if row["origin_night"] == 0:
                source = self._read(relative).decode("utf-8")
                segments = [part.splitlines() for part in re.split(r"\n\s*\n", source) if part.strip()]
            else:
                if relative not in self.diffs:
                    patch = self._read(relative)
                    signed, _ = corpus._parse_diff(patch)
                    self.diffs[relative] = patch.decode("utf-8").split("\n"), signed
                lines, signed = self.diffs[relative]
                headers = dict.fromkeys(
                    line.hunk_number for line in signed.values() if file in (line.old_path, line.new_path)
                )
                segments = []
                for line_number in headers:
                    hunk = []
                    for index in range(line_number, len(lines)):
                        text = lines[index]
                        if text == r"\ No newline at end of file":
                            continue
                        if text[:1] not in _SIGNS:
                            break
                        hunk.append(f"{_SIGNS[text[0]]} {text[1:]}")
                    if hunk:
                        segments.append(hunk)
            if not segments:
                raise ValueError(f"No source excerpt for {row['row_id']} in {relative} ({file})")
            self.documents[key] = segments
        return self.documents[key]


def _words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)}


def select_excerpt(segments, question: str, answer: str, tokenizer, *, max_tokens: int) -> str:
    """Rank local source windows using the training question and gold answer body."""
    query, gold = _words(question), _words(answer)
    terms = query | gold
    tokens_by_segment = [
        [_words(line.split("] ", 1)[-1] if line.startswith(tuple(_SIGNS.values())) else line) for line in segment]
        for segment in segments
    ]
    frequencies = Counter(word for segment in tokens_by_segment for words in segment for word in words)

    def score(words):
        return sum((1 + 2 * (word in gold)) / math.sqrt(frequencies[word]) for word in sorted(words & terms))

    candidates = []
    for index, (segment, words) in enumerate(zip(segments, tokens_by_segment, strict=True)):
        for line_index, line_words in enumerate(words):
            nearby = set().union(*words[max(0, line_index - 2) : line_index + 3])
            signed = segment[line_index].startswith(("[CURRENT]", "[PREVIOUS]"))
            candidates.append((score(nearby) + score(line_words) + 0.25 * signed, -index, -line_index))
    _, segment_key, line_key = max(candidates)
    lines = segments[-segment_key]
    line_index = -line_key
    start = end = line_index

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    excerpt = lines[start]
    if len(encode(excerpt)) > max_tokens:
        # Center an oversized line around its strongest overlapping word,
        # retaining the diff sign even if left-hand text must be omitted.
        sign = next((label + " " for label in _SIGNS.values() if excerpt.startswith(label)), "")
        body = excerpt.removeprefix(sign)
        matches = [match for match in _WORD.finditer(body) if match[0].casefold() in terms]
        anchor = max(matches, key=lambda match: score({match[0].casefold()}), default=None)
        ids = encode(body)
        before = len(encode(body[: anchor.start()])) if anchor else 0
        width = max_tokens - len(encode(sign))
        while width > 0:
            left = max(0, min(before - width // 3, len(ids) - width))
            candidate = sign + tokenizer.decode(ids[left : left + width])
            if candidate.strip() and len(encode(candidate)) <= max_tokens:
                return candidate
            width -= 1
        raise ValueError("Cannot fit a source line in the excerpt budget")

    while start > 0 or end + 1 < len(lines):
        left = "\n".join(lines[start - 1 : end + 1]) if start > 0 else ""
        right = "\n".join(lines[start : end + 2]) if end + 1 < len(lines) else ""
        left_fits = bool(left) and len(encode(left)) <= max_tokens
        right_fits = bool(right) and len(encode(right)) <= max_tokens
        if left_fits and (not right_fits or line_index - start <= end - line_index):
            start -= 1
            excerpt = left
        elif right_fits:
            end += 1
            excerpt = right
        else:
            break
    if not excerpt.strip():
        raise ValueError("Empty training source excerpt")
    return excerpt


@dataclass(frozen=True)
class PreparedAux:
    student: list[tuple[list[int], int]]
    teacher: list[tuple[list[int], int]]
    evidence: list[dict]


def teacher_user_message(row: dict, excerpt: str) -> str:
    return (
        f"{_TEACHER_INSTRUCTION}\n\nSource: {row['source_file']}, {row['source_date']}\n"
        f"{excerpt}\n\nQuestion: {row['messages'][1]['content']}"
    )


def prepare(tokenizer, rows: list[dict], sources: OriginSources, *, cap: int, window: int) -> PreparedAux:
    student = prepare_sft_dataset(tokenizer, rows, max_seq_len=cap)
    teacher_rows, evidence = [], []
    for row in rows:
        system, user, gold = row["messages"]
        if system != {"role": "system", "content": corpus.READER_SYSTEM} or user["role"] != "user":
            raise ValueError(f"Unexpected clean training prompt: {row['row_id']}")
        source_file, source_date = row["source_file"], row["source_date"]
        question = user["content"]
        answer = gold["content"].removesuffix(f" [source: {source_file}, {source_date}]")
        excerpt = select_excerpt(sources.segments(row), question, answer, tokenizer, max_tokens=window)
        count = len(tokenizer.encode(excerpt, add_special_tokens=False))
        if not 0 < count <= window:
            raise ValueError(f"Invalid source token count: {row['row_id']}")
        prompt = teacher_user_message(row, excerpt)
        teacher_rows.append({"messages": [system, dict(user, content=prompt), gold]})
        relative = sources.relative_path(row)
        evidence.append(
            {
                "row_id": row["row_id"],
                "origin_night": row["origin_night"],
                "source_path": relative,
                "source_sha256": sources.input_hashes[relative],
                "source_file": source_file,
                "source_date": source_date,
                "excerpt": excerpt,
                "excerpt_tokens": count,
                "teacher_user_message": prompt,
            }
        )
    teacher = prepare_sft_dataset(tokenizer, teacher_rows, max_seq_len=cap)
    for entry, (student_ids, student_offset), (teacher_ids, teacher_offset) in zip(
        evidence,
        student,
        teacher,
        strict=True,
    ):
        if student_ids[student_offset:] != teacher_ids[teacher_offset:]:
            raise ValueError(f"Teacher and student gold tokens differ: {entry['row_id']}")
        entry.update(
            student_length=len(student_ids),
            student_offset=student_offset,
            teacher_length=len(teacher_ids),
            teacher_offset=teacher_offset,
            supervised_tokens=len(student_ids) - student_offset,
        )
    return PreparedAux(student, teacher, evidence)


def completion_logits(logits, lengths, width: int):
    """Gather compact shifted completion logits and mask EOS-inclusive gold lengths."""
    import mlx.core as mx

    start, end = lengths[:, :1], lengths[:, 1:2]
    target_indices = start + mx.arange(width)[None, :]
    positions = mx.minimum(target_indices, end - 1) - 1
    selected = logits[mx.arange(logits.shape[0])[:, None], positions]
    return selected, (target_indices >= start) & (target_indices < end)


def teacher_targets(model, examples, *, slot: int, width: int):
    """Materialize detached targets in the prior-slot inference phase."""
    import mlx.core as mx

    from memo_sleep.memory import slots

    pad_to = max(len(ids) for ids, _ in examples)
    batch = mx.array([ids + [0] * (pad_to - len(ids)) for ids, _ in examples])
    lengths = mx.array([(offset, len(ids)) for ids, offset in examples])
    try:
        slots.set_inference(model, slot)
        model.eval()
        logits, mask = completion_logits(model(batch[:, :-1]), lengths, width)
        targets = mx.stop_gradient(logits)
        count = mask.sum()
        mx.eval(targets, count)
        return targets, int(count.item())
    finally:
        slots.set_phase(model, slot)
        model.train()


def loss(model, batch, lengths, targets, *, js_weight: float, temperature: float, mixture: float):
    """Use one student forward for both losses. The first return is differentiated."""
    import mlx.core as mx

    from memo_sleep.memory import train

    logits = model(batch[:, :-1])
    ce, ntoks = train.sft_loss_from_logits(logits, batch, lengths)
    if js_weight == 0:
        return ce, ce, mx.zeros_like(ce), ntoks, ntoks
    student, mask = completion_logits(logits, lengths, targets.shape[1])
    js, js_tokens = train.distill_logits_loss(
        student,
        targets,
        mask,
        temperature=temperature,
        mixture=mixture,
    )
    return ce + js_weight * js, ce, js, ntoks, js_tokens


def fit(
    model,
    rows: list[dict],
    prepared: PreparedAux,
    *,
    slot: int,
    steps: int,
    batch_size: int,
    lr: float,
    max_seq_len: int,
    weight_decay: float,
    grad_checkpoint: bool,
    seed: int,
    slot_seed: int,
    js_weight: float = 0.1,
    temperature: float = 1.0,
    mixture: float = 0.5,
    log_every: int = 10,
    verbose: bool = True,
    compile: bool = True,
) -> tuple[list[float], dict]:
    """Train one fixed, length-bucketed epoch with synchronous teacher targets."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from memo_sleep.memory import slots, train
    from memo_sleep.memory.batching import iterate_sft_batches

    if (
        not rows
        or batch_size < 1
        or steps != math.ceil(len(rows) / batch_size)
        or len(rows) != len(prepared.student)
        or len(rows) != len(prepared.teacher)
        or [row["row_id"] for row in rows] != [row["row_id"] for row in prepared.evidence]
    ):
        raise ValueError("Auxiliary training requires one fully prepared assigned epoch")
    batch_size = min(batch_size, len(rows))
    microbatch_indices = []
    batches = iterate_sft_batches(
        prepared.student,
        batch_size,
        max_seq_len,
        seed=seed,
        on_batch_indices=microbatch_indices.append,
    )
    mx.random.seed(slot_seed)
    slots.set_phase(model, slot)
    n_train = slots.trainable_param_count(model)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def objective(model, batch, lengths, targets):
        return loss(model, batch, lengths, targets, js_weight=js_weight, temperature=temperature, mixture=mixture)

    loss_vg = nn.value_and_grad(model, objective)
    state = [model.state, optimizer.state, mx.random.state]

    def update(batch, lengths, targets):
        values, gradients = loss_vg(model, batch, lengths, targets)
        optimizer.update(model, gradients)
        return values

    step = mx.compile(update, inputs=state, outputs=state) if compile else update
    losses, components = [], []
    ntoks_total = 0
    mx.reset_peak_memory()
    started = time.perf_counter()
    first_update = started
    try:
        for i in range(1, steps + 1):
            batch, lengths = next(batches)
            indices = microbatch_indices[-1]
            student = [prepared.student[index] for index in indices]
            if lengths.tolist() != [[offset, len(ids)] for ids, offset in student]:
                raise ValueError("Student batch bounds differ from prepared gold completion")
            teacher = [prepared.teacher[index] for index in indices]
            gold_counts = [len(ids) - offset for ids, offset in teacher]
            targets, teacher_count = teacher_targets(model, teacher, slot=slot, width=max(gold_counts))
            if teacher_count != sum(gold_counts):
                raise ValueError("Teacher target mask differs from prepared gold completion")
            with train._grad_checkpoint(model, grad_checkpoint):
                values = step(batch, lengths, targets)
                mx.eval(state, values)
            total, ce, js, ce_tokens, js_tokens = (value.item() for value in values)
            del targets, values
            if (
                not all(math.isfinite(loss) for loss in (total, ce, js))
                or ce_tokens != teacher_count
                or js_tokens != teacher_count
            ):
                raise ValueError(f"Invalid auxiliary loss or completion mask at update {i}")
            ntoks_total += ce_tokens
            losses.append(total)
            components.append(
                {
                    "ce": ce,
                    "js": js,
                    "total": total,
                    "ce_tokens": ce_tokens,
                    "js_tokens": int(js_tokens),
                    "teacher_tokens": teacher_count,
                }
            )
            if i == 1:
                first_update = time.perf_counter()
            if verbose and (i == 1 or i % log_every == 0 or i == steps):
                elapsed = time.perf_counter() - started
                print(
                    f"[aux slot {slot}] step {i}/{steps} CE {ce:.4f} JS {js:.4f} total {total:.4f} "
                    f"| {elapsed / i:.2f}s/step | {ntoks_total / elapsed:.0f} tok/s "
                    f"| peak {mx.get_peak_memory() / 2**30:.2f} GB",
                    flush=True,
                )
    finally:
        model.eval()
    finished = time.perf_counter()
    elapsed = finished - started
    exposures = Counter(index for group in microbatch_indices for index in group)
    return losses, {
        "slot": slot,
        "steps": steps,
        "batch_size": batch_size,
        "trainable": n_train,
        "sec_per_step": elapsed / steps,
        "sec_per_step_steady": (finished - first_update) / (steps - 1) if steps > 1 else elapsed,
        "tokens": ntoks_total,
        "tok_per_sec": ntoks_total / elapsed,
        "peak_gb": mx.get_peak_memory() / 2**30,
        "batch_seed": seed,
        "slot_seed": slot_seed,
        "microbatch_indices": microbatch_indices,
        "microbatch_sizes": [len(group) for group in microbatch_indices],
        "total_examples_seen": sum(exposures.values()),
        "example_exposures": [
            {"index": index, "fact_id": row["fact_id"], "count": exposures[index]} for index, row in enumerate(rows)
        ],
        "auxiliary_updates": components,
    }
