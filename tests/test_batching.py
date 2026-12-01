from collections import Counter

import mlx.core as mx
import pytest

from memo_sleep.memory.batching import iterate_sft_batches


class TokenDataset:
    """Preprocessed (tokens, prompt_offset) rows like CacheDataset produces."""

    def __init__(self, count):
        self.rows = [([i + 1] * (i + 2), 1) for i in range(count)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _indices_for_epoch(callback_batches):
    return [index for batch in callback_batches for index in batch]


def test_remainder_batch_exposes_all_21_rows_once_per_epoch():
    batches = []
    iterator = iterate_sft_batches(
        TokenDataset(21),
        batch_size=8,
        max_seq_length=128,
        on_batch_indices=batches.append,
    )

    next(iterator)
    next(iterator)
    next(iterator)

    assert sorted(_indices_for_epoch(batches)) == list(range(21))
    assert sorted(map(len, batches)) == [5, 8, 8]
    assert len(Counter(_indices_for_epoch(batches))) == 21


def test_epochs_repeat_and_batch_order_is_seeded():
    def first_two_epochs(seed):
        seen = []
        iterator = iterate_sft_batches(
            TokenDataset(10),
            4,
            128,
            seed=seed,
            on_batch_indices=seen.append,
        )
        for _ in range(6):
            next(iterator)
        return seen

    assert first_two_epochs(23) == first_two_epochs(23)
    batches = first_two_epochs(23)
    assert sorted(_indices_for_epoch(batches[:3])) == list(range(10))
    assert sorted(_indices_for_epoch(batches[3:])) == list(range(10))


def test_dataset_smaller_than_batch_size_uses_partial_batch():
    seen = []
    iterator = iterate_sft_batches(
        TokenDataset(2),
        batch_size=8,
        max_seq_length=32,
        on_batch_indices=seen.append,
    )
    batch, lengths = next(iterator)
    mx.eval(batch, lengths)

    assert len(seen[0]) == 2
    assert batch.shape[0] == 2
    assert lengths.tolist() == [[1, 2], [1, 3]]


def test_upstream_padding_prompt_offsets_and_truncation_contract():
    dataset = [([11, 12, 13, 14], 2), ([21, 22, 23], 1)]
    batch, lengths = next(
        iterate_sft_batches(
            dataset,
            batch_size=2,
            max_seq_length=3,
        )
    )
    mx.eval(batch, lengths)

    # mlx-lm pads to one past a multiple of 32 (capped at max_seq_length),
    # retains prompt offsets, and clips each stored sequence length.
    assert batch.shape == (2, 3)
    assert lengths.tolist() == [[1, 3], [2, 3]]
    assert batch.tolist() == [[21, 22, 23], [11, 12, 13]]


@pytest.mark.parametrize(
    ("dataset", "batch_size", "max_seq_length"),
    [(TokenDataset(0), 1, 8), (TokenDataset(1), 0, 8), (TokenDataset(1), 1, 0)],
)
def test_rejects_invalid_batch_inputs(dataset, batch_size, max_seq_length):
    with pytest.raises(ValueError):
        next(iterate_sft_batches(dataset, batch_size, max_seq_length))
