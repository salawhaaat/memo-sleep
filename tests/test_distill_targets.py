import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from memo_sleep.data import corpus
from memo_sleep.memory import distill


class CharTokenizer:
    eos_token_id = 1

    def encode(self, text, *, add_special_tokens=False):
        return [ord(char) + 2 for char in text]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(chr(token - 2) if token > 1 else "!" for token in ids)

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        tokens = self.encode("".join(f"<{msg['role']}>{msg['content']}" for msg in messages))
        return tokens + self.encode("<assistant>") if add_generation_prompt else tokens + [self.eos_token_id]


def canonical_row(row_id, night, question, answer, *, source_file="guide.mdx"):
    date = f"2026-07-{night + 1:02d}"
    return {
        "row_id": row_id,
        "fact_id": f"fact-{row_id}",
        "origin_night": night,
        "source_file": source_file,
        "source_date": date,
        "replay": False,
        "messages": [
            {"role": "system", "content": corpus.READER_SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"{answer} [source: {source_file}, {date}]"},
        ],
    }


def _write_input(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return corpus.sha256(path.read_bytes())


def test_teacher_preparation_uses_paraphrase_and_origin_signed_window(tmp_path):
    source = "src/oss/langgraph/guide.mdx"
    distractor = "unchanged material with no query match\n" * 30
    patch = (
        f"diff --git a/{source} b/{source}\n--- a/{source}\n+++ b/{source}\n"
        "@@ -1,32 +1,32 @@\n"
        + "".join(f" {line}\n" for line in distractor.splitlines())
        + "-The retry limit is old_limit.\n+The retry limit is new_limit.\n Reference nearby.\n"
    )
    inputs = {
        relative: _write_input(tmp_path, relative, text)
        for relative, text in {
            "data/nights/night_01/diff.patch": patch,
            "data/nights/night_00/snapshot/guide.mdx": (
                "The first unrelated paragraph.\n\n" + "padding " * 100 + "The socket alias is publish_v3.\n"
            ),
        }.items()
    }
    rows = [
        canonical_row("new", 1, "What is the retry limit now?", "new_limit"),
        canonical_row("replay", 0, "Which socket alias publishes?", "publish_v3"),
    ]
    rows[0]["question"] = "HELD OUT CANONICAL WORDING"
    rows[1]["replay"] = True
    prep = distill.prepare(CharTokenizer(), rows, distill.OriginSources(tmp_path, inputs), cap=1024, window=150)
    diff, snapshot = prep.evidence
    assert "[PREVIOUS] The retry limit is old_limit." in diff["excerpt"]
    assert "[CURRENT] The retry limit is new_limit." in diff["excerpt"]
    assert "[UNCHANGED]" in diff["excerpt"]
    assert "removed historical text" in diff["teacher_user_message"]
    assert diff["teacher_user_message"].endswith(rows[0]["messages"][1]["content"])
    assert "HELD OUT CANONICAL WORDING" not in diff["teacher_user_message"]
    assert "publish_v3" in snapshot["excerpt"]
    assert "first unrelated" not in snapshot["excerpt"]
    assert snapshot["source_path"].split("/")[-3] == "night_00"
    for entry, (s, so), (t, to) in zip(prep.evidence, prep.student, prep.teacher, strict=True):
        assert s[so:] == t[to:]
        assert s[-1] == CharTokenizer.eos_token_id
        assert len(s[so:]) == entry["supervised_tokens"]
        assert len(entry["excerpt"]) == entry["excerpt_tokens"] <= 150


def test_source_changes_and_teacher_cap_fail_before_training(tmp_path):
    path = "data/nights/night_00/snapshot/guide.mdx"
    row = canonical_row("snapshot", 0, "Question?", "GoldAnswer")
    digest = _write_input(tmp_path, path, "GoldAnswer " + "x" * 999)
    source = distill.OriginSources(tmp_path, {path: digest})
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        distill.prepare(CharTokenizer(), [row], source, cap=500, window=384)
    (tmp_path / path).write_text("changed")
    with pytest.raises(ValueError, match="Frozen source hash changed"):
        source.verify_input(path)


@pytest.fixture
def mocked_engine(monkeypatch):
    package = sys.modules["memo_sleep.memory"]
    events = []
    mx = ModuleType("mlx.core")
    mx.array = np.array
    mx.arange = np.arange
    mx.minimum = np.minimum
    mx.zeros_like = np.zeros_like
    mx.stop_gradient = lambda values: (events.append("detach"), np.copy(values))[1]
    mx.eval = lambda *args: events.append("eval")
    mx.random = SimpleNamespace(seed=lambda seed: events.append(("seed", seed)), state={})
    mx.reset_peak_memory = lambda: None
    mx.get_peak_memory = lambda: 512

    def compile_step(step, **kwargs):
        def run(*args):
            events.append("step")
            return step(*args)

        return run

    mx.compile = compile_step
    nn = ModuleType("mlx.nn")
    nn.value_and_grad = lambda model, fn: lambda *args: (fn(*args), {})
    optim = ModuleType("mlx.optimizers")

    def update(model, gradients):
        assert model.training and model.active == model.slot + 1
        events.append("update")

    optim.AdamW = lambda **kwargs: SimpleNamespace(state={}, update=update)
    mlx = ModuleType("mlx")
    for module in (mx, nn, optim):
        setattr(mlx, module.__name__.split(".")[-1], module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "mlx", mlx)

    class Model:
        state = {}
        training = False
        active = 0
        slot = -1
        fail = False

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def __call__(self, tokens):
            events.append(("forward", self.active, self.training))
            if self.fail:
                raise RuntimeError("teacher forward failed")
            values = np.arange(tokens.size * 3).reshape(*tokens.shape, 3).astype("float32")
            return values / 20 + self.active * np.array([0.2, 0.0, -0.1])

    def set_inference(model, slot):
        model.active, model.slot = slot, -1
        events.append(("inference", slot))

    def set_phase(model, slot):
        model.active, model.slot = slot + 1, slot
        events.append(("phase", slot))

    slots = SimpleNamespace(set_inference=set_inference, set_phase=set_phase, trainable_param_count=lambda model: 6)
    monkeypatch.setattr(package, "slots", slots, raising=False)

    def mask(lengths, width):
        indices = np.arange(1, width + 1)
        return (indices >= lengths[:, :1]) & (indices < lengths[:, 1:2])

    def ce(logits, batch, lengths):
        target = mask(lengths, logits.shape[1])
        return np.float32(0.5), target.sum()

    def js(logits, teacher, target, *, temperature, mixture):
        assert temperature == 1 and mixture == 0.5
        assert logits.shape == teacher.shape
        return np.float32(0.25), target.sum().astype("float32")

    @contextlib.contextmanager
    def checkpoint(model, enabled):
        assert model.training and model.slot >= 0
        yield

    train = SimpleNamespace(sft_loss_from_logits=ce, distill_logits_loss=js, _grad_checkpoint=checkpoint)
    monkeypatch.setattr(package, "train", train, raising=False)

    upstream = ModuleType("mlx_lm.tuner.trainer")

    def pad(dataset, **kwargs):
        maxlen = max(len(tokens) for tokens, _ in dataset) + 2
        yield (
            np.array([tokens + [0] * (maxlen - len(tokens)) for tokens, _ in dataset]),
            np.array([[offset, len(tokens)] for tokens, offset in dataset]),
        )

    upstream.iterate_batches = pad
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    spec = importlib.util.spec_from_file_location(
        "memo_sleep.memory.batching", Path(distill.__file__).with_name("batching.py")
    )
    batching = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, batching)
    spec.loader.exec_module(batching)
    return Model(), events


def test_teacher_detaches_materializes_and_restores_even_on_failure(mocked_engine):
    model, events = mocked_engine
    targets, count = distill.teacher_targets(model, [([7, 8, 0, 1], 2), ([2, 4, 1], 1)], slot=2, width=3)
    assert count == 4
    assert targets.shape == (2, 3, 3)
    assert events == [("inference", 2), ("forward", 2, False), "detach", "eval", ("phase", 2)]
    assert model.training and model.active == 3
    model.fail = True
    with pytest.raises(RuntimeError, match="teacher forward failed"):
        distill.teacher_targets(model, [([7, 8, 1], 1)], slot=2, width=2)
    assert model.training and model.active == 3 and model.slot == 2


def test_completion_logits_shift_eos_and_exclude_padding(mocked_engine):
    logits = np.arange(2 * 6 * 2).reshape(2, 6, 2)
    selected, mask = distill.completion_logits(logits, np.array([[2, 5], [1, 3]]), 3)
    np.testing.assert_array_equal(mask, [[True, True, True], [True, True, False]])
    np.testing.assert_array_equal(selected[0], logits[0, 1:4])
    np.testing.assert_array_equal(selected[1, :2], logits[1, :2])


def test_fit_uses_single_student_forward_and_tracks_real_batches(mocked_engine):
    model, events = mocked_engine
    rows = [{"row_id": str(i), "fact_id": f"f{i}"} for i in range(5)]
    student = [([3] * length + [1], length - gold + 1) for length, gold in [(6, 2), (3, 2), (5, 3), (4, 3), (7, 2)]]
    teacher = [([2, 2, 2] + tokens, offset + 3) for tokens, offset in student]
    prepared = distill.PreparedAux(student, teacher, rows)
    losses, stats = distill.fit(
        model,
        rows,
        prepared,
        slot=3,
        steps=3,
        batch_size=2,
        lr=0.0001,
        max_seq_len=32,
        weight_decay=0,
        grad_checkpoint=True,
        seed=19,
        slot_seed=20261132,
        verbose=False,
    )
    forwards = [event for event in events if isinstance(event, tuple) and event[0] == "forward"]
    assert forwards == [("forward", 3, False), ("forward", 4, True)] * 3
    assert len(losses) == 3 and losses == pytest.approx([0.525] * 3)
    assert stats["tokens"] == 12
    assert stats["batch_seed"] == 19
    assert sorted(stats["microbatch_indices"]) == [[1, 3], [2, 0], [4]]
    assert stats["microbatch_sizes"] == list(map(len, stats["microbatch_indices"]))
    assert all(row["count"] == 1 for row in stats["example_exposures"])
    assert stats["total_examples_seen"] == 5
    assert all(
        update["ce_tokens"] == update["js_tokens"] == update["teacher_tokens"] for update in stats["auxiliary_updates"]
    )
    assert not model.training and model.slot == 3
