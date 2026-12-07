"""
Transformer (encoder-decoder) implemented from scratch in TensorFlow / Keras.

Reference: Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
           https://arxiv.org/abs/1706.03762

Conventions
-----------
* Token id 0 is <pad>.
* Masks use 1 = BLOCKED, 0 = allowed. They are added to the attention scores
  as `mask * -1e9` before the softmax.
* Post-LayerNorm residual blocks, as in the original paper.
"""
import numpy as np
import tensorflow as tf


def positional_encoding(max_len, d_model):

    pos = np.arange(max_len)[:, np.newaxis]

    i = np.arange(d_model)[np.newaxis, :]

    angle_rates = 1 / np.power(
        10000,
        (2 * (i // 2)) / np.float32(d_model)
    )

    angle_rads = pos * angle_rates

    # Even indices: sine
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])

    # Odd indices: cosine
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    return tf.cast(angle_rads, dtype=tf.float32)


def create_padding_mask(seq):
    # seq: (batch, seq_len)  ->  (batch, 1, 1, seq_len)
    mask = tf.cast(tf.math.equal(seq, 0), tf.float32)
    return mask[:, tf.newaxis, tf.newaxis, :]


def create_look_ahead_mask(size):
    # (size, size): 1 above the diagonal (future tokens), 0 elsewhere
    return 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)


def scaled_dot_product_attention(Q, K, V, attn_mask=None):
    # Q, K, V: (..., seq_len, depth)
    scores = tf.matmul(Q, K, transpose_b=True)          # (..., seq_q, seq_k)

    d_k = tf.cast(tf.shape(K)[-1], tf.float32)
    scores = scores / tf.math.sqrt(d_k)

    if attn_mask is not None:
        scores += attn_mask * -1e9                      # blocked -> -inf

    attention_weights = tf.nn.softmax(scores, axis=-1)
    output = tf.matmul(attention_weights, V)
    return output, attention_weights


class MultiHeadAttention(tf.keras.layers.Layer):

    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads

        self.W_Q = tf.keras.layers.Dense(d_model)
        self.W_K = tf.keras.layers.Dense(d_model)
        self.W_V = tf.keras.layers.Dense(d_model)
        self.W_O = tf.keras.layers.Dense(d_model)

    def split_heads(self, x, batch_size):
        # (batch, seq, d_model) -> (batch, heads, seq, depth)
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, q, k, v, attn_mask=None):
        batch_size = tf.shape(q)[0]

        Q = self.split_heads(self.W_Q(q), batch_size)
        K = self.split_heads(self.W_K(k), batch_size)
        V = self.split_heads(self.W_V(v), batch_size)

        attn_out, attn_weights = scaled_dot_product_attention(Q, K, V, attn_mask)

        # (batch, heads, seq, depth) -> (batch, seq, d_model)
        attn_out = tf.transpose(attn_out, perm=[0, 2, 1, 3])
        attn_out = tf.reshape(attn_out, (batch_size, -1, self.d_model))

        return self.W_O(attn_out), attn_weights


def point_wise_ffn(d_model, d_ff):
    return tf.keras.Sequential([
        tf.keras.layers.Dense(d_ff, activation="relu"),
        tf.keras.layers.Dense(d_model)
    ])


class EncoderLayer(tf.keras.layers.Layer):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = point_wise_ffn(d_model, d_ff)

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)

    def call(self, x, training=False, padding_mask=None):

        # Self-attention
        attn_out, _ = self.mha(x, x, x, attn_mask=padding_mask)
        attn_out = self.dropout1(attn_out, training=training)
        x = self.norm1(x + attn_out)

        # Feed-forward
        ffn_out = self.ffn(x)
        ffn_out = self.dropout2(ffn_out, training=training)
        return self.norm2(x + ffn_out)


class DecoderLayer(tf.keras.layers.Layer):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):
        super().__init__()

        self.self_mha = MultiHeadAttention(d_model, num_heads)
        self.cross_mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = point_wise_ffn(d_model, d_ff)

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
        self.dropout3 = tf.keras.layers.Dropout(dropout_rate)

    def call(self, x, enc_output, training=False,
             look_ahead_mask=None, padding_mask=None):

        # 1. Masked self-attention
        attn1, _ = self.self_mha(x, x, x, attn_mask=look_ahead_mask)
        attn1 = self.dropout1(attn1, training=training)
        x = self.norm1(x + attn1)

        # 2. Cross-attention (q from decoder, k/v from encoder)
        attn2, cross_weights = self.cross_mha(x, enc_output, enc_output, attn_mask=padding_mask)
        attn2 = self.dropout2(attn2, training=training)
        x = self.norm2(x + attn2)

        # 3. Feed-forward
        ffn_out = self.ffn(x)
        ffn_out = self.dropout3(ffn_out, training=training)
        return self.norm3(x + ffn_out), cross_weights


class Encoder(tf.keras.layers.Layer):

    def __init__(self, num_layers, d_model, num_heads, d_ff,
                 vocab_size, max_len, dropout_rate=0.1):
        super().__init__()
        self.d_model = d_model

        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model)
        self.pos_encoding = positional_encoding(max_len, d_model)   # (max_len, d_model)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

        self.enc_layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout_rate)
            for _ in range(num_layers)
        ]

    def call(self, x, training=False, padding_mask=None):
        seq_len = tf.shape(x)[1]

        x = self.embedding(x)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[tf.newaxis, :seq_len, :]
        x = self.dropout(x, training=training)

        for layer in self.enc_layers:
            x = layer(x, training=training, padding_mask=padding_mask)
        return x


class Decoder(tf.keras.layers.Layer):

    def __init__(self, num_layers, d_model, num_heads, d_ff,
                 vocab_size, max_len, dropout_rate=0.1):
        super().__init__()
        self.d_model = d_model

        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model)
        self.pos_encoding = positional_encoding(max_len, d_model)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

        self.dec_layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout_rate)
            for _ in range(num_layers)
        ]

    def call(self, x, enc_output, training=False,
             look_ahead_mask=None, padding_mask=None):
        seq_len = tf.shape(x)[1]

        x = self.embedding(x)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[tf.newaxis, :seq_len, :]
        x = self.dropout(x, training=training)

        cross_attention = []
        for layer in self.dec_layers:
            x, cross_weights = layer(x, enc_output, training=training,
                                     look_ahead_mask=look_ahead_mask,
                                     padding_mask=padding_mask)
            cross_attention.append(cross_weights)
        return x, cross_attention


class Transformer(tf.keras.Model):

    def __init__(self, num_layers, d_model, num_heads, d_ff,
                 vocab_size, max_len, dropout_rate=0.1):
        super().__init__()

        self.encoder = Encoder(num_layers, d_model, num_heads, d_ff,
                               vocab_size, max_len, dropout_rate)
        self.decoder = Decoder(num_layers, d_model, num_heads, d_ff,
                               vocab_size, max_len, dropout_rate)
        self.final_layer = tf.keras.layers.Dense(vocab_size)

    def call(self, inputs, training=False, return_attention=False):
        src, tgt = inputs                                   # (B, S), (B, T)

        enc_padding_mask = create_padding_mask(src)         # (B,1,1,S)

        look_ahead = create_look_ahead_mask(tf.shape(tgt)[1])   # (T,T)
        tgt_padding_mask = create_padding_mask(tgt)             # (B,1,1,T)
        dec_self_mask = tf.maximum(tgt_padding_mask, look_ahead)  # (B,1,T,T)

        enc_output = self.encoder(src, training=training,
                                  padding_mask=enc_padding_mask)

        dec_output, cross_attention = self.decoder(
            tgt, enc_output, training=training,
            look_ahead_mask=dec_self_mask,
            padding_mask=enc_padding_mask)

        logits = self.final_layer(dec_output)               # (B, T, vocab)

        if return_attention:                                # for visualisation
            return logits, cross_attention
        return logits


loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction="none"
)

def masked_loss(y_true, y_pred):
    loss = loss_object(y_true, y_pred)                     # (B, T)
    mask = tf.cast(tf.not_equal(y_true, 0), loss.dtype)
    loss *= mask
    return tf.reduce_sum(loss) / tf.reduce_sum(mask)


def masked_accuracy(y_true, y_pred):
    pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    y_true = tf.cast(y_true, tf.int32)
    match = tf.cast(tf.equal(y_true, pred), tf.float32)
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    return tf.reduce_sum(match * mask) / tf.reduce_sum(mask)


class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):

    def __init__(self, d_model, warmup_steps=4000):
        super().__init__()
        self.d_model = tf.cast(d_model, tf.float32)
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        arg1 = tf.math.rsqrt(step)
        arg2 = step * (self.warmup_steps ** -1.5)
        return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)

    def get_config(self):
        return {"d_model": float(self.d_model), "warmup_steps": self.warmup_steps}
