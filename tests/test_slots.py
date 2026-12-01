"""Unit tests for the LoRA slot mechanism on a tiny toy model (no 4B download)."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from memo_sleep.memory.slots import (
    apply_slots,
    load_all,
    load_slot,
    save_all,
    save_slot,
    set_inference,
    set_phase,
    slot_modules,
    slot_param_count,
    slot_state,
    trainable_param_count,
)

D = 64


class Block(nn.Module):
    def __init__(self, quantized: bool):
        super().__init__()
        self.q_proj = nn.Linear(D, D, bias=False)
        self.down_proj = nn.Linear(D, D, bias=False)
        self.other = nn.Linear(D, D, bias=False)  # not targeted
        if quantized:
            self.q_proj = nn.QuantizedLinear.from_linear(self.q_proj, group_size=32, bits=4)
            self.down_proj = nn.QuantizedLinear.from_linear(self.down_proj, group_size=32, bits=4)

    def __call__(self, x):
        return x + self.down_proj(nn.gelu(self.q_proj(x))) + 0.1 * self.other(x)


class Toy(nn.Module):
    def __init__(self, quantized=True, n_layers=2):
        super().__init__()
        self.layers = [Block(quantized) for _ in range(n_layers)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class WrappedToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Toy()

    def __call__(self, x):
        return self.model(x)


def make(quantized=True, K=4, r=4, **kw):
    mx.random.seed(0)
    m = Toy(quantized)
    x = mx.random.normal((3, 5, D))
    base_out = m(x)
    mx.eval(base_out)
    apply_slots(m, num_slots=K, rank=r, alpha=2 * r, keys=("q_proj", "down_proj"), **kw)
    return m, x, base_out


def train_steps(m, x, n=5, lr=1e-2):
    target = mx.random.normal(x.shape)
    opt = optim.Adam(learning_rate=lr)
    lvg = nn.value_and_grad(m, lambda mod, a: ((mod(a) - target) ** 2).mean())
    for _ in range(n):
        loss, g = lvg(m, x)
        opt.update(m, g)
        mx.eval(m.parameters(), opt.state)
    return loss


def snap(m, i):
    return {k: np.array(v).tobytes() for k, v in slot_state(m, i).items()}


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("lazy", [True, False])
def test_masked_equals_base(quantized, lazy):
    m, x, base_out = make(quantized, lazy=lazy)
    assert len(slot_modules(m)) == 4  # 2 layers x 2 keys, "other" untouched
    set_inference(m, 0)
    assert mx.array_equal(m(x), base_out).item()
    # even with non-zero B in masked slots, the output is exactly the base
    set_phase(m, 0)
    train_steps(m, x)
    set_inference(m, 0)
    assert mx.array_equal(m(x), base_out).item()


def test_param_counts():
    m, _, _ = make(K=4, r=4)
    assert slot_param_count(m) == 4 * 4 * (D + D)
    set_phase(m, 0)
    assert trainable_param_count(m) == slot_param_count(m)
    set_phase(m, 2)
    assert trainable_param_count(m) == slot_param_count(m)
    set_inference(m, 3)
    assert trainable_param_count(m) == 0


def test_unlock_fresh_slot_is_noop():
    m, x, _ = make()
    set_phase(m, 0)
    train_steps(m, x)
    set_inference(m, 1)
    out1 = m(x)
    set_phase(m, 1)  # unlock fresh slot 1 (B=0)
    assert mx.array_equal(m(x), out1).item()


def test_frozen_slot_untouched():
    m, x, _ = make()
    set_phase(m, 0)
    train_steps(m, x)
    before0 = snap(m, 0)
    set_phase(m, 1)
    before1 = snap(m, 1)
    loss = train_steps(m, x, n=5)
    assert np.isfinite(loss.item())
    assert snap(m, 0) == before0  # byte-identical
    assert snap(m, 1) != before1  # slot 1 did learn
    # base weights untouched too
    for _, sm in slot_modules(m):
        assert not sm.linear.trainable_parameters()


def test_save_load_roundtrip(tmp_path):
    m, x, _ = make()
    for s in range(2):
        set_phase(m, s)
        train_steps(m, x)
    set_inference(m, 2)
    ref = m(x)
    mx.eval(ref)
    save_all(m, tmp_path / "all", base_model="toy")
    save_slot(m, 1, tmp_path / "s1.safetensors")

    # fresh model with same base weights (same seed), load everything
    m2, _, _ = make()
    cfg = load_all(m2, tmp_path / "all")
    assert cfg["saved_slots"] == 2 and cfg["base_model"] == "toy"
    assert mx.allclose(m2(x), ref, atol=0, rtol=0).item()

    # single-slot load: corrupt slot 1, then restore it
    for _, sm in slot_modules(m2):
        sm.slots[1].b = sm.slots[1].b + 1.0
    load_slot(m2, 1, tmp_path / "s1.safetensors")
    assert mx.array_equal(m2(x), ref).item()

    # load_all onto a bare base (no apply_slots beforehand)
    mx.random.seed(0)
    m3 = Toy(True)
    load_all(m3, tmp_path / "all")
    assert mx.array_equal(m3(x), ref).item()


def test_too_many_slots():
    m, _, _ = make(K=2)
    with pytest.raises(ValueError):
        set_phase(m, 2)


def test_apply_slots_to_wrapped_model():
    model = WrappedToy()
    apply_slots(model, num_slots=2, rank=4, alpha=8, keys=("q_proj",))
    assert len(slot_modules(model)) == len(model.model.layers)
    set_phase(model, 0)
    assert trainable_param_count(model) > 0


def test_num_layers_zero_does_not_target_every_layer():
    model = Toy()
    with pytest.raises(ValueError, match="no linear layers"):
        apply_slots(model, num_slots=2, rank=4, alpha=8, keys=("q_proj",), num_layers=0)
