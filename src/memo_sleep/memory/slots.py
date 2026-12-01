"""Pre-allocated LoRA "slots" -- the weight-memory mechanism of SLEEP (arXiv 2606.03979).

Every targeted linear layer gets K low-rank adapter slots (A_i, B_i). A sleep cycle
``n`` *unlocks* slot ``n``:

* slots ``i < n``  -> frozen, active (old memories, never touched again)
* slot  ``i == n`` -> trainable, active (tonight's memory)
* slots ``i > n``  -> masked (contribute exactly zero, no compute)

Forward: ``y = base(x) + sum_{i < n_active} scale * (x @ A_i) @ B_i``.

A_i is initialised like mlx_lm's ``LoRALinear`` (uniform +-1/sqrt(in)), B_i = 0, so
unlocking a fresh slot leaves the outputs unchanged. Slots are allocated lazily on
first unlock by default (a masked, never-unlocked slot is mathematically zero, so
allocating it eagerly only costs memory). Pass ``lazy=False`` to pre-allocate all K.

Parameter budget for Qwen3-4B (36 layers, hidden 2560, inter 9728, q 4096, kv 1024):
per layer, per unit of rank, the 7 projections cost
q 6656 + k 3584 + v 3584 + o 6656 + gate 12288 + up 12288 + down 12288 = 57,344.
-> rank 64, all 7 projections, all 36 layers: 132.1M params / slot (528 MB fp32,
   264 MB bf16). Use ``slot_budget()`` to compute other configurations.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

ALL_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj")
CONFIG_NAME = "slots_config.json"


def _slot_file(i: int) -> str:
    return f"slot_{i:02d}.safetensors"


class LoRASlot(nn.Module):
    """One (A, B) pair. Kept as its own Module so it can be frozen/unfrozen alone."""

    def __init__(self, input_dims: int, output_dims: int, r: int, dtype=mx.float32):
        super().__init__()
        bound = 1 / math.sqrt(input_dims)
        self.a = mx.random.uniform(low=-bound, high=bound, shape=(input_dims, r)).astype(dtype)
        self.b = mx.zeros((r, output_dims), dtype=dtype)


class SlotLoRALinear(nn.Module):
    """A (quantized) linear plus K LoRA slots, of which the first ``n_active`` are used."""

    def __init__(
        self,
        linear: nn.Module,
        num_slots: int,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
        lazy: bool = True,
        dtype=mx.float32,
    ):
        super().__init__()
        output_dims, input_dims = linear.weight.shape
        if isinstance(linear, nn.QuantizedLinear):
            input_dims = input_dims * 32 // linear.bits
        self.linear = linear
        self.slots = [] if lazy else [LoRASlot(input_dims, output_dims, rank, dtype) for _ in range(num_slots)]
        self.dropout = nn.Dropout(p=dropout)
        # Python-level (non-parameter) config. Underscore-free names are still not
        # parameters because they are not mx.arrays / Modules.
        self.input_dims, self.output_dims = input_dims, output_dims
        self.num_slots, self.rank, self.alpha = num_slots, rank, alpha
        self.scale = alpha / rank
        self.slot_dtype = dtype
        self.n_active = 0  # slots [0, n_active) contribute
        self.train_slot = -1  # index of the trainable slot (dropout is applied to it only)
        self.mixed_precision = True

    @staticmethod
    def from_base(linear, **kw) -> SlotLoRALinear:
        return SlotLoRALinear(linear, **kw)

    def ensure_allocated(self, n: int) -> None:
        if n > self.num_slots:
            raise ValueError(f"requested {n} slots but only {self.num_slots} pre-allocated")
        if len(self.slots) < n:
            new = [
                LoRASlot(self.input_dims, self.output_dims, self.rank, self.slot_dtype)
                for _ in range(n - len(self.slots))
            ]
            self.slots = list(self.slots) + new

    def __call__(self, x):
        y = self.linear(x)
        if self.n_active == 0:
            return y
        # Mixed precision: slot masters may be fp32, but the matmuls run in the
        # activation dtype (bf16 for Qwen3). Mixing fp32 weights with bf16
        # activations would promote every LoRA matmul to fp32 (~1.6x slower step).
        dt = x.dtype if self.mixed_precision else None
        z = None
        for i in range(self.n_active):
            s = self.slots[i]
            xi = self.dropout(x) if i == self.train_slot else x
            a, b = (s.a, s.b) if dt is None else (s.a.astype(dt), s.b.astype(dt))
            zi = (xi @ a) @ b
            z = zi if z is None else z + zi
        return y + (self.scale * z).astype(x.dtype)


# --------------------------------------------------------------------------- apply


def slot_modules(model: nn.Module) -> list[tuple[str, SlotLoRALinear]]:
    return [(k, m) for k, m in model.named_modules() if isinstance(m, SlotLoRALinear)]


def model_layers(model: nn.Module) -> list[nn.Module]:
    """Return decoder layers for bare toy models and mlx-lm wrapped models."""
    layers = getattr(model, "layers", None)
    if layers is None:
        layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("model has no decoder layers")
    return layers


def apply_slots(
    model: nn.Module,
    num_slots: int = 8,
    rank: int = 64,
    alpha: float = 128.0,
    keys: Sequence[str] = ALL_KEYS,
    num_layers: int | None = None,
    dropout: float = 0.0,
    lazy: bool = True,
    dtype=mx.float32,
    base_model: str | None = None,
) -> nn.Module:
    """Replace target linears in the decoder layers (all if ``num_layers`` is None) with
    ``SlotLoRALinear``. ``keys`` match the last path component (e.g. ``q_proj``)
    or a full in-layer path (e.g. ``self_attn.q_proj``). Freezes the base."""
    all_layers = model_layers(model)
    layers = all_layers if num_layers is None else all_layers[-num_layers:] if num_layers > 0 else []
    keys = tuple(keys)
    n = 0
    for layer in layers:
        repl = []
        for path, m in layer.named_modules():
            if not isinstance(m, (nn.Linear, nn.QuantizedLinear)):
                continue
            if path in keys or path.split(".")[-1] in keys:
                repl.append(
                    (
                        path,
                        SlotLoRALinear(
                            m, num_slots=num_slots, rank=rank, alpha=alpha, dropout=dropout, lazy=lazy, dtype=dtype
                        ),
                    )
                )
        if repl:
            layer.update_modules(tree_unflatten(repl))
            n += len(repl)
    if n == 0:
        raise ValueError(f"no linear layers matched keys={keys}")
    model._slot_config = dict(
        num_slots=num_slots,
        rank=rank,
        alpha=alpha,
        keys=list(keys),
        num_layers=num_layers,
        dropout=dropout,
        dtype=str(dtype).replace("mlx.core.", ""),
        base_model=base_model,
    )
    model.freeze()
    return model


def _set(model: nn.Module, n_active: int, train_slot: int) -> None:
    mods = slot_modules(model)
    for _, m in mods:  # allocate first: freshly created modules start unfrozen
        m.ensure_allocated(n_active)
    model.freeze()
    for _, m in mods:
        m.n_active = n_active
        m.train_slot = train_slot
        if 0 <= train_slot < n_active:
            m.slots[train_slot].unfreeze()


def set_phase(model: nn.Module, active_slot: int) -> None:
    """Sleep ``active_slot``: slots < active_slot frozen+active, slot active_slot
    trainable+active, the rest masked. The base model is frozen."""
    _set(model, active_slot + 1, active_slot)


def set_inference(model: nn.Module, n_active: int) -> None:
    """Use slots [0, n_active) with everything frozen."""
    _set(model, n_active, -1)


# --------------------------------------------------------------------------- io


def slot_state(model: nn.Module, i: int) -> dict[str, mx.array]:
    out = {}
    for path, m in slot_modules(model):
        if i < len(m.slots):
            out[f"{path}.a"] = m.slots[i].a
            out[f"{path}.b"] = m.slots[i].b
    return out


def save_slot(model: nn.Module, i: int, path: str | Path) -> None:
    """Save only slot ``i`` tensors (a single .safetensors file)."""
    state = slot_state(model, i)
    if not state:
        raise ValueError(f"slot {i} is not allocated")
    mx.save_safetensors(str(path), state)


def load_slot(model: nn.Module, i: int, path: str | Path) -> None:
    w = mx.load(str(path))
    for p, m in slot_modules(model):
        m.ensure_allocated(i + 1)
        if f"{p}.a" not in w:
            raise KeyError(f"{p}.a missing from {path}")
        m.slots[i].a = w[f"{p}.a"]
        m.slots[i].b = w[f"{p}.b"]
        if i != m.train_slot:
            m.slots[i].freeze()
    mx.eval([m.slots[i].parameters() for _, m in slot_modules(model)])


def save_all(
    model: nn.Module, directory: str | Path, n_slots: int | None = None, base_model: str | None = None
) -> None:
    """Write ``slots_config.json`` + one file per allocated slot."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    mods = slot_modules(model)
    allocated = min(len(m.slots) for _, m in mods)
    n = allocated if n_slots is None else n_slots
    cfg = dict(getattr(model, "_slot_config", {}))
    if base_model:
        cfg["base_model"] = base_model
    cfg["saved_slots"] = n
    cfg["n_active"] = mods[0][1].n_active
    for i in range(n):
        save_slot(model, i, d / _slot_file(i))
    (d / CONFIG_NAME).write_text(json.dumps(cfg, indent=2))


def load_config(directory: str | Path) -> dict:
    return json.loads((Path(directory) / CONFIG_NAME).read_text())


def load_all(model: nn.Module, directory: str | Path, apply: bool = True) -> dict:
    """Load a ``save_all`` directory. If ``apply`` and the model has no slots yet,
    ``apply_slots`` is called with the saved config. Ends in ``set_inference`` with
    all saved slots active."""
    d = Path(directory)
    cfg = load_config(d)
    if apply and not slot_modules(model):
        dtype = getattr(mx, cfg.get("dtype", "float32"))
        apply_slots(
            model,
            cfg["num_slots"],
            cfg["rank"],
            cfg["alpha"],
            cfg["keys"],
            cfg.get("num_layers"),
            cfg.get("dropout", 0.0),
            dtype=dtype,
            base_model=cfg.get("base_model"),
        )
    for i in range(cfg["saved_slots"]):
        load_slot(model, i, d / _slot_file(i))
    set_inference(model, cfg["saved_slots"])
    return cfg


# --------------------------------------------------------------------------- stats


def trainable_param_count(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def slot_param_count(model: nn.Module, i: int = 0) -> int:
    """Parameters in one slot (computed from shapes, works for unallocated slots)."""
    return sum(m.rank * (m.input_dims + m.output_dims) for _, m in slot_modules(model))


def slot_budget(
    rank: int,
    keys: Iterable[str] = ALL_KEYS,
    num_layers: int = 36,
    num_slots: int = 8,
    hidden: int = 2560,
    inter: int = 9728,
    q_out: int = 4096,
    kv_out: int = 1024,
    bytes_per: int = 4,
) -> dict:
    """Closed-form slot parameter/memory budget (defaults = Qwen3-4B)."""
    dims = dict(
        q_proj=(hidden, q_out),
        k_proj=(hidden, kv_out),
        v_proj=(hidden, kv_out),
        o_proj=(q_out, hidden),
        gate_proj=(hidden, inter),
        up_proj=(hidden, inter),
        down_proj=(inter, hidden),
    )
    per_slot = num_layers * rank * sum(sum(dims[k]) for k in keys)
    return dict(
        params_per_slot=per_slot,
        mb_per_slot=per_slot * bytes_per / 2**20,
        mb_all_slots=num_slots * per_slot * bytes_per / 2**20,
        # active slot needs params + grads + 2 Adam moments (all in slot dtype)
        mb_train_overhead=4 * per_slot * bytes_per / 2**20,
    )


def print_budget(model: nn.Module | None = None, **kw) -> None:
    if model is not None and slot_modules(model):
        cfg = getattr(model, "_slot_config", {})
        n = slot_param_count(model)
        print(
            f"[slots] {len(slot_modules(model))} slot-linears, rank {cfg.get('rank')}, "
            f"K={cfg.get('num_slots')}: {n / 1e6:.1f}M params/slot "
            f"({n * 4 / 2**20:.0f} MB fp32), all K: {cfg.get('num_slots', 0) * n * 4 / 2**30:.2f} GB fp32"
        )
    else:
        b = slot_budget(**kw)
        print(
            f"[slots] {b['params_per_slot'] / 1e6:.1f}M params/slot, "
            f"{b['mb_per_slot']:.0f} MB/slot, {b['mb_all_slots'] / 1024:.2f} GB all slots"
        )
