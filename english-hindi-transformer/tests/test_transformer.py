"""
Unit tests for the from-scratch Transformer.

They check the properties that are easiest to get wrong:
masking, shapes, padding invariance, causality and the loss/metric helpers.
"""
import numpy as np
import pytest
import tensorflow as tf

from src.transformer import (
    CustomSchedule,
    MultiHeadAttention,
    Transformer,
    create_look_ahead_mask,
    create_padding_mask,
    masked_accuracy,
    masked_loss,
    positional_encoding,
    scaled_dot_product_attention,
)

VOCAB, MAX_LEN = 40, 16


@pytest.fixture(scope="module")
def model():
    tf.keras.utils.set_random_seed(0)
    return Transformer(num_layers=2, d_model=64, num_heads=4, d_ff=128,
                       vocab_size=VOCAB, max_len=MAX_LEN, dropout_rate=0.1)


def rand_ids(batch, length, seed=0):
    rng = np.random.default_rng(seed)
    return tf.constant(rng.integers(4, VOCAB, (batch, length)), dtype=tf.int32)


# ---------------------------------------------------------------- masks
def test_padding_mask_marks_only_pad_tokens():
    mask = create_padding_mask(tf.constant([[5, 7, 0, 0]]))
    assert mask.shape == (1, 1, 1, 4)
    assert mask.numpy().ravel().tolist() == [0, 0, 1, 1]


def test_look_ahead_mask_is_strictly_upper_triangular():
    mask = create_look_ahead_mask(4).numpy()
    assert np.array_equal(mask, np.triu(np.ones((4, 4)), k=1))


# ---------------------------------------------------------------- attention
def test_attention_weights_are_a_distribution_and_respect_mask():
    Q = tf.random.normal((2, 3, 5, 8))
    K = tf.random.normal((2, 3, 5, 8))
    V = tf.random.normal((2, 3, 5, 8))
    mask = create_look_ahead_mask(5)
    out, w = scaled_dot_product_attention(Q, K, V, mask)

    assert out.shape == (2, 3, 5, 8)
    np.testing.assert_allclose(tf.reduce_sum(w, -1).numpy(), 1.0, atol=1e-5)
    assert float(tf.reduce_max(w * mask)) < 1e-6      # future positions get ~0


def test_multi_head_attention_shapes():
    mha = MultiHeadAttention(d_model=64, num_heads=8)
    x = tf.random.normal((2, 10, 64))
    out, w = mha(x, x, x)
    assert out.shape == (2, 10, 64)
    assert w.shape == (2, 8, 10, 10)


def test_d_model_must_divide_by_num_heads():
    with pytest.raises(AssertionError):
        MultiHeadAttention(d_model=60, num_heads=8)


def test_positional_encoding_shape_and_range():
    pe = positional_encoding(MAX_LEN, 64)
    assert pe.shape == (MAX_LEN, 64)
    assert float(tf.reduce_max(tf.abs(pe))) <= 1.0


# ---------------------------------------------------------------- full model
def test_output_shape(model):
    logits = model((rand_ids(3, 10), rand_ids(3, 7, seed=1)), training=False)
    assert logits.shape == (3, 7, VOCAB)


def test_handles_variable_sequence_lengths(model):
    for s, t in [(4, 3), (12, 9), (MAX_LEN, MAX_LEN)]:
        out = model((rand_ids(2, s), rand_ids(2, t, seed=2)), training=False)
        assert out.shape == (2, t, VOCAB)


def test_padding_does_not_change_output(model):
    """Adding extra <pad> tokens to the source must not change the logits."""
    src = rand_ids(3, 6)
    tgt = rand_ids(3, 8, seed=3)
    pad = lambda n: tf.concat([src, tf.zeros((3, n), tf.int32)], axis=1)

    a = model((pad(2), tgt), training=False)
    b = model((pad(8), tgt), training=False)
    np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-4)


def test_decoder_is_causal(model):
    """Changing future target tokens must not change earlier logits."""
    src = rand_ids(3, 9)
    tgt = rand_ids(3, 8, seed=4)
    tgt_changed = tf.concat([tgt[:, :5], rand_ids(3, 3, seed=99)], axis=1)

    a = model((src, tgt), training=False)
    b = model((src, tgt_changed), training=False)
    np.testing.assert_allclose(a[:, :5].numpy(), b[:, :5].numpy(), atol=1e-6)
    assert float(tf.reduce_max(tf.abs(a[:, 5:] - b[:, 5:]))) > 1e-4


def test_return_attention(model):
    _, attn = model((rand_ids(2, 9), rand_ids(2, 6, seed=5)),
                    training=False, return_attention=True)
    assert len(attn) == 2                              # one per decoder layer
    assert attn[0].shape == (2, 4, 6, 9)               # (batch, heads, tgt, src)


def test_dropout_only_active_in_training(model):
    src, tgt = rand_ids(2, 8), rand_ids(2, 6, seed=6)
    a = model((src, tgt), training=False)
    b = model((src, tgt), training=False)
    np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)   # deterministic
    c = model((src, tgt), training=True)
    assert float(tf.reduce_max(tf.abs(a - c))) > 1e-4             # dropout changes it


# ---------------------------------------------------------------- loss / schedule
def test_masked_loss_ignores_padding():
    y_true = tf.constant([[1, 2, 0, 0]])
    logits_good = tf.one_hot([[1, 2, 3, 3]], 5) * 20.0     # right where it matters
    logits_bad_on_pad = tf.one_hot([[1, 2, 4, 4]], 5) * 20.0
    a = float(masked_loss(y_true, logits_good))
    b = float(masked_loss(y_true, logits_bad_on_pad))
    assert a == pytest.approx(b, abs=1e-6)                 # pad positions ignored
    assert a < 1e-3


def test_masked_accuracy_ignores_padding():
    y_true = tf.constant([[1, 2, 0, 0]])
    logits = tf.one_hot([[1, 2, 4, 4]], 5) * 20.0
    assert float(masked_accuracy(y_true, logits)) == pytest.approx(1.0)


def test_lr_schedule_warms_up_then_decays():
    sched = CustomSchedule(d_model=64, warmup_steps=100)
    lr = [float(sched(s)) for s in (1, 50, 100, 400, 1600)]
    assert lr[0] < lr[1] < lr[2]                           # warmup
    assert lr[2] > lr[3] > lr[4]                           # decay
