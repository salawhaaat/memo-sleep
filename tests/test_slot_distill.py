import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from memo_sleep.memory.train import distill_loss


class FixedLogits(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = mx.array(logits)

    def __call__(self, tokens):
        return mx.broadcast_to(self.logits, (*tokens.shape, self.logits.shape[-1]))


def _softmax(values):
    values = np.asarray(values, dtype=np.float64)
    values -= values.max(axis=-1, keepdims=True)
    probs = np.exp(values)
    return probs / probs.sum(axis=-1, keepdims=True)


def test_generalized_js_masks_prompt_and_padding_tokens():
    student_logits = np.array([0.3, -0.2, 0.1])
    teacher_logits = np.array([-0.5, 0.7, 0.0])
    student = FixedLogits(student_logits)
    teacher = mx.broadcast_to(mx.array(teacher_logits), (1, 3, 3))
    batch = mx.array([[1, 2, 3, 0]])
    lengths = mx.array([[1, 2]])

    loss, ntoks = distill_loss(
        student,
        lambda _batch, _lengths: teacher,
        batch,
        lengths,
    )
    mx.eval(loss, ntoks)

    p_student = _softmax(student_logits)
    p_teacher = _softmax(teacher_logits)
    p_mix = (p_student + p_teacher) / 2
    expected = 0.5 * np.sum(p_student * np.log(p_student / p_mix))
    expected += 0.5 * np.sum(p_teacher * np.log(p_teacher / p_mix))
    assert float(loss) == pytest.approx(expected, rel=1e-5)
    assert int(ntoks) == 2


def test_generalized_js_is_zero_for_matching_distributions():
    logits = mx.array([0.2, 1.0, -0.4])
    student = FixedLogits(logits)
    teacher = mx.broadcast_to(logits, (1, 2, 3))

    loss, _ = distill_loss(
        student,
        lambda _batch, _lengths: teacher,
        mx.array([[1, 2, 0]]),
        mx.array([[1, 2]]),
    )
    mx.eval(loss)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_reverse_kl_matches_student_to_teacher_kl():
    student_logits = mx.array([0.3, -0.2, 0.1])
    teacher_logits = mx.array([-0.5, 0.7, 0.0])
    student = FixedLogits(student_logits)
    teacher = mx.broadcast_to(teacher_logits, (1, 2, 3))

    loss, _ = distill_loss(
        student,
        lambda _batch, _lengths: teacher,
        mx.array([[1, 2, 0]]),
        mx.array([[1, 2]]),
        kind="reverse_kl",
    )
    mx.eval(loss)

    p_student = _softmax(np.asarray(student_logits))
    p_teacher = _softmax(np.asarray(teacher_logits))
    expected = np.sum(p_student * np.log(p_student / p_teacher))
    assert float(loss) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"temperature": 0}, "temperature must be positive"),
        ({"mixture": 1}, "mixture must be between 0 and 1"),
        ({"kind": "forward_kl"}, "kind must be"),
    ],
)
def test_distillation_rejects_invalid_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        distill_loss(
            FixedLogits([0.2, 0.0]),
            lambda *_: mx.zeros((1, 2, 2)),
            mx.array([[1, 2, 0]]),
            mx.array([[1, 2]]),
            **kwargs,
        )


def test_distillation_requires_aligned_logits():
    with pytest.raises(ValueError, match="aligned to student logits"):
        distill_loss(
            FixedLogits([0.2, 0.0]),
            lambda *_: mx.zeros((1, 1, 2)),
            mx.array([[1, 2, 0]]),
            mx.array([[1, 2]]),
        )
