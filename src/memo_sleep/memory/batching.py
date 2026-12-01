"""SFT batching that keeps remainder examples in the training stream.

The upstream mlx-lm iterator owns tensor padding, truncation, and prompt-offset
handling. This module only chooses which dataset examples go into each batch.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator

from mlx_lm.tuner.trainer import iterate_batches as mlx_iterate_batches


def _item_length(dataset, index: int) -> int:
    item = dataset[index]
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return len(item[0])
    return len(item)


def iterate_sft_batches(
    dataset,
    batch_size: int,
    max_seq_length: int,
    seed: int = 0,
    on_batch_indices: Callable[[list[int]], None] | None = None,
) -> Iterator:
    """Yield padded SFT batches forever, including each epoch's final partial batch.

    Examples are sorted by sequence length, grouped into batches, then the batch
    groups are shuffled with a local RNG. ``on_batch_indices`` receives the source
    dataset indices in the same order as examples passed to mlx-lm for that batch.
    """
    if len(dataset) < 1:
        raise ValueError("dataset must not be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_seq_length < 1:
        raise ValueError("max_seq_length must be positive")

    ordered = sorted(range(len(dataset)), key=lambda i: _item_length(dataset, i))
    groups = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng = random.Random(seed)

    while True:
        for group_index in rng.sample(range(len(groups)), len(groups)):
            indices = groups[group_index]
            if on_batch_indices is not None:
                on_batch_indices(list(indices))
            items = [dataset[index] for index in indices]
            upstream = mlx_iterate_batches(
                dataset=items,
                batch_size=len(items),
                max_seq_length=max_seq_length,
                loop=False,
                seed=None,
            )
            yield next(upstream)


__all__ = ["iterate_sft_batches"]
