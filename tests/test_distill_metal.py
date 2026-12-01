"""Tiny-model auxiliary gradients and update parity, run with Metal available."""

import pytest

from memo_sleep.memory import distill


def test_zero_auxiliary_gradient_and_update_match_ce():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from memo_sleep.memory import slots, train

    class Tokenizer:
        eos_token_id = 15

        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            text = "".join(f"<{msg['role']}>{msg['content']}" for msg in messages)
            text += "<assistant>" if add_generation_prompt else ""
            ids = [ord(char) % 14 + 1 for char in text]
            return ids if add_generation_prompt else ids + [self.eos_token_id]

        def decode(self, ids, **kwargs):
            return "".join(chr(i + 64) for i in ids)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

        def __call__(self, x):
            return mx.tanh(self.q_proj(x))

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(16, 8)
            self.layers = [Block()]
            self.output = nn.Linear(8, 16)

        def __call__(self, tokens):
            x = self.embedding(tokens)
            x = mx.cumsum(x, axis=1) / mx.arange(1, tokens.shape[1] + 1)[None, :, None]
            return self.output(self.layers[0](x))

    def model():
        mx.random.seed(71)
        tiny = TinyLM()
        slots.apply_slots(tiny, num_slots=2, rank=2, alpha=4, keys=("q_proj",))
        slots.set_phase(tiny, 0)
        for _, module in slots.slot_modules(tiny):
            module.slots[0].b = mx.full(module.slots[0].b.shape, 0.01)
        mx.random.seed(901)
        slots.set_phase(tiny, 1)
        mx.eval(tiny.parameters())
        return tiny

    rows = [
        {
            "row_id": str(i),
            "fact_id": f"f{i}",
            "messages": [
                {"role": "user", "content": "Q" * (i + 1)},
                {"role": "assistant", "content": "A" * (i + 2)},
            ],
        }
        for i in range(3)
    ]
    tokenizer = Tokenizer()
    student = train.prepare_sft_dataset(tokenizer, rows, max_seq_len=128)
    teacher = [([3, 4, 5] + ids, offset + 3) for ids, offset in student]
    prepared = distill.PreparedAux(student, teacher, rows)
    ce_model, aux_model = model(), model()
    ce_stats = {}
    options = dict(
        slot=1,
        steps=2,
        batch_size=2,
        lr=0.0001,
        max_seq_len=128,
        weight_decay=0,
        grad_checkpoint=True,
        seed=17,
        slot_seed=901,
        verbose=False,
    )

    ce_losses = train.sft(ce_model, tokenizer, rows, **options, stats=ce_stats)
    aux_losses, aux_stats = distill.fit(aux_model, rows, prepared, **options, js_weight=0)
    assert aux_losses == pytest.approx(ce_losses, abs=1e-6)
    assert aux_stats["microbatch_indices"] == ce_stats["microbatch_indices"]
    assert aux_stats["tokens"] == ce_stats["tokens"]
    assert aux_stats["example_exposures"] == ce_stats["example_exposures"]
    for slot in (0, 1):
        for key, value in slots.slot_state(ce_model, slot).items():
            assert mx.allclose(value, slots.slot_state(aux_model, slot)[key], atol=1e-7).item()

    # Compare the gradients directly on a mixed-length padded batch and
    # check that the nonzero objective has no gradient to teacher logits.
    sample, lengths = next(train.iterate_sft_batches(student, 3, 128))
    ce_value_grad = nn.value_and_grad(aux_model, train.sft_loss)

    def aux_objective(model, batch, bounds, targets):
        return distill.loss(model, batch, bounds, targets, js_weight=0, temperature=1, mixture=0.5)

    aux_value_grad = nn.value_and_grad(aux_model, aux_objective)
    teacher_logits, count = distill.teacher_targets(aux_model, teacher, slot=1, width=5)
    _, ce_grads = ce_value_grad(aux_model, sample, lengths)
    _, aux_grads = aux_value_grad(aux_model, sample, lengths, teacher_logits)
    assert count == 12
    for (ce_path, ce_gradient), (aux_path, aux_gradient) in zip(
        tree_flatten(ce_grads),
        tree_flatten(aux_grads),
        strict=True,
    ):
        assert ce_path == aux_path
        assert mx.array_equal(ce_gradient, aux_gradient).item()

    def objective_with_teacher(targets):
        return distill.loss(aux_model, sample, lengths, targets, js_weight=0.1, temperature=1, mixture=0.5)[0]

    assert mx.all(mx.grad(objective_with_teacher)(teacher_logits) == 0).item()
    positive_losses, positive_stats = distill.fit(aux_model, rows, prepared, **options)
    assert all(loss > 0 for loss in positive_losses)
    assert all(update["js"] > 0 for update in positive_stats["auxiliary_updates"])
