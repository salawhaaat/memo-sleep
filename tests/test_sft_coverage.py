"""Tiny local SFT integration test for full example exposure accounting."""

import math

import mlx.core as mx
import mlx.nn as nn
import pytest

from memo_sleep.memory import slots, train


class TinyTokenizer:
    eos_token_id = 15
    eos_token_ids = [15]

    def apply_chat_template(self, messages, add_generation_prompt=False, return_dict=False, **kwargs):
        text = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
        tokens = [(ord(char) % 14) + 1 for char in text]
        if not add_generation_prompt:
            tokens.append(self.eos_token_id)
        return tokens

    def decode(self, tokens, *, skip_special_tokens=False):
        return "".join(chr(token + 64) for token in tokens)


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)

    def __call__(self, x):
        return nn.tanh(self.q_proj(x))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.layers = [TinyBlock()]
        self.lm_head = nn.Linear(8, 16)

    def __call__(self, tokens):
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


@pytest.mark.parametrize("compile_step", [False, True])
def test_sft_uses_remainder_batch_and_records_examples_across_grad_accumulation(compile_step):
    mx.random.seed(4)
    model = TinyLM()
    slots.apply_slots(model, num_slots=1, rank=2, alpha=4, keys=("q_proj",))
    records = [
        {
            "fact_id": f"fact-{index}",
            "messages": [
                {"role": "user", "content": f"Q{index}"},
                {"role": "assistant", "content": f"A{index}"},
            ],
        }
        for index in range(21)
    ]
    stats = {}

    losses = train.sft(
        model,
        TinyTokenizer(),
        records,
        slot=0,
        steps=3,
        batch_size=8,
        grad_accum=2,
        max_seq_len=256,
        compile=compile_step,
        grad_checkpoint=compile_step,
        stats=stats,
        verbose=False,
        seed=23,
        slot_seed=42,
    )

    assert len(losses) == 3
    assert sorted(stats["microbatch_sizes"][:3]) == [5, 8, 8]
    assert sorted(stats["microbatch_sizes"][3:]) == [5, 8, 8]
    indices = stats["microbatch_indices"]
    assert [len(batch) for batch in indices] == stats["microbatch_sizes"]
    for epoch in (indices[:3], indices[3:]):
        assert sorted(i for batch in epoch for i in batch) == list(range(21))
    assert stats["batch_seed"] == 23
    assert stats["slot_seed"] == 42
    assert stats["tokens"] == 2 * (10 * 3 + 11 * 4)
    assert stats["total_examples_seen"] == 42
    assert [row["count"] for row in stats["example_exposures"]] == [2] * 21
    assert [row["fact_id"] for row in stats["example_exposures"]] == [f"fact-{index}" for index in range(21)]
    assert all(math.isfinite(float(loss)) for loss in losses)
