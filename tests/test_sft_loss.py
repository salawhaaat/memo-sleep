import math

import mlx.core as mx
import pytest

from memo_sleep.memory import train


def test_sft_scores_only_shifted_completion_tokens_including_zero_and_eos():
    batch = mx.array([[1, 0, 3, 0, 0], [2, 1, 1, 3, 0]])
    lengths = mx.array([[1, 3], [2, 4]])
    logits = [
        [[0.9, -0.5, 0.3, -0.1], [0.2, 0.3, 0.4, 0.5], [-4, 4, 0, 0], [0, 0, 0, 0]],
        [[0, 0, 0, 0], [-0.2, 0.8, 0.1, -0.4], [0.4, 0.3, 0.2, 0.1], [3, 2, 1, 0]],
    ]
    expected_losses = []
    for row, pos, target in [(0, 0, 0), (0, 1, 3), (1, 1, 1), (1, 2, 3)]:
        scores = logits[row][pos]
        expected_losses.append(math.log(sum(math.exp(x) for x in scores)) - scores[target])

    class FixedLM:
        calls = 0

        def __call__(self, inputs):
            self.calls += 1
            assert inputs.tolist() == [[1, 0, 3, 0], [2, 1, 1, 3]]
            return mx.array(logits)

    model = FixedLM()
    loss, count = train.sft_loss(model, batch, lengths)
    assert model.calls == 1
    assert count.item() == len(expected_losses)
    assert loss.item() == pytest.approx(sum(expected_losses) / len(expected_losses))
    assert train.completion_mask(lengths, 4).tolist() == [
        [True, True, False, False],
        [False, True, True, False],
    ]

    padded_batch = mx.pad(batch, [(0, 0), (0, 5)])
    padded_logits = mx.pad(mx.array(logits), [(0, 0), (0, 5), (0, 0)])
    padded_loss, padded_count = train.sft_loss_from_logits(padded_logits, padded_batch, lengths)
    assert padded_count.item() == count.item()
    assert padded_loss.item() == pytest.approx(loss.item())


@pytest.mark.parametrize(
    "options",
    [
        {"steps": 0},
        {"batch_size": -1},
        {"grad_accum": 0},
        {"max_seq_len": 0},
        {"lr": 0},
        {"lr": float("nan")},
        {"lr": float("inf")},
    ],
)
def test_sft_rejects_invalid_options_before_model_or_rng_changes(monkeypatch, options):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid settings must fail before preparing the dataset or changing model state")

    monkeypatch.setattr(train, "prepare_sft_dataset", unexpected)
    monkeypatch.setattr(train.mx.random, "seed", unexpected)
    monkeypatch.setattr(train, "set_phase", unexpected)
    with pytest.raises(ValueError, match=next(iter(options))):
        train.sft(None, None, [], slot=0, **options)
