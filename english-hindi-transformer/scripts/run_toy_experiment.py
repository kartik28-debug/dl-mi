"""
Sanity-check experiment: teach the Transformer to REVERSE a sequence of letters.

    input : d k a z m
    output: m z a k d

Why this task?  It is impossible to solve without working self-attention,
cross-attention, masking and teacher forcing, and it trains in about a minute
on a CPU, so every claim in the README can be reproduced.

Outputs (written to ./results):
    toy_training_log.csv     loss / accuracy per epoch
    toy_loss_curve.png       training curves
    toy_predictions.md       input -> expected -> predicted for held-out data
    toy_cross_attention.png  what the decoder looks at (should be anti-diagonal)
    toy_summary.json         headline numbers
"""
import csv
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.transformer import CustomSchedule, Transformer, masked_accuracy, masked_loss

# ------------------------------------------------------------------ config
SEED = 42
PAD, UNK, BOS, EOS = 0, 1, 2, 3
LETTERS = "abcdefghijklmnopqrstuvwxyz"          # ids 4..29
VOCAB = 4 + len(LETTERS)
MIN_LEN, MAX_SEQ = 3, 10
MAX_LEN = MAX_SEQ + 2                           # + BOS/EOS
N_TRAIN, N_TEST = 20000, 1000
EPOCHS, BATCH = 15, 64
CFG = dict(num_layers=2, d_model=64, num_heads=4, d_ff=128, dropout_rate=0.1)

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)
rng = np.random.default_rng(SEED)


# ------------------------------------------------------------------ data
def decode(ids):
    return " ".join(LETTERS[i - 4] for i in ids if i >= 4)


def make_pairs(n, exclude=frozenset()):
    pairs, seen = [], set()
    while len(pairs) < n:
        length = int(rng.integers(MIN_LEN, MAX_SEQ + 1))
        seq = tuple(int(x) for x in rng.integers(4, VOCAB, length))
        if seq in seen or seq in exclude:
            continue
        seen.add(seq)
        pairs.append(seq)
    return pairs


def to_arrays(seqs):
    def pad(row):
        row = [BOS] + list(row) + [EOS]
        return row + [PAD] * (MAX_LEN - len(row))
    src = np.array([pad(s) for s in seqs], dtype=np.int32)
    tgt = np.array([pad(s[::-1]) for s in seqs], dtype=np.int32)
    return src, tgt


train_seqs = make_pairs(N_TRAIN)
test_seqs = make_pairs(N_TEST, exclude=frozenset(train_seqs))   # never seen in training
src_tr, tgt_tr = to_arrays(train_seqs)
src_te, tgt_te = to_arrays(test_seqs)

train_ds = (tf.data.Dataset.from_tensor_slices((src_tr, tgt_tr))
            .shuffle(N_TRAIN, seed=SEED).batch(BATCH)
            .map(lambda s, t: ((s, t[:, :-1]), t[:, 1:]))   # teacher forcing
            .prefetch(tf.data.AUTOTUNE))

# ------------------------------------------------------------------ model
model = Transformer(vocab_size=VOCAB, max_len=MAX_LEN, **CFG)
model.compile(
    optimizer=tf.keras.optimizers.Adam(CustomSchedule(CFG["d_model"], warmup_steps=400),
                                       beta_1=0.9, beta_2=0.98, epsilon=1e-9),
    loss=masked_loss, metrics=[masked_accuracy])

print(f"Training {EPOCHS} epochs on {N_TRAIN} sequences ...")
t0 = time.time()
hist = model.fit(train_ds, epochs=EPOCHS, verbose=2)
train_seconds = time.time() - t0
model.save_weights(os.path.join(RESULTS, "toy_model.weights.h5"))
n_params = model.count_params()

# ------------------------------------------------------------------ log + curves
with open(os.path.join(RESULTS, "toy_training_log.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "loss", "token_accuracy"])
    for i, (l, a) in enumerate(zip(hist.history["loss"], hist.history["masked_accuracy"]), 1):
        w.writerow([i, f"{l:.4f}", f"{a:.4f}"])

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(range(1, EPOCHS + 1), hist.history["loss"], marker="o")
ax[0].set(title="Training loss (padding masked)", xlabel="epoch", ylabel="cross-entropy")
ax[1].plot(range(1, EPOCHS + 1), hist.history["masked_accuracy"], marker="o", color="tab:green")
ax[1].set(title="Token accuracy (padding masked)", xlabel="epoch", ylim=(0, 1.02))
for a in ax:
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "toy_loss_curve.png"), dpi=150)
plt.close()


# ------------------------------------------------------------------ greedy decoding
def greedy_decode(src):
    src = tf.constant(src)
    b = src.shape[0]
    out = tf.fill((b, 1), BOS)
    done = tf.zeros((b,), tf.bool)
    for _ in range(MAX_LEN - 1):
        logits = model((src, out), training=False)
        nxt = tf.argmax(logits[:, -1, :], axis=-1, output_type=tf.int32)
        nxt = tf.where(done, PAD, nxt)
        out = tf.concat([out, nxt[:, None]], axis=1)
        done = done | tf.equal(nxt, EOS)
        if bool(tf.reduce_all(done)):
            break
    return out.numpy()


def clean(row):
    ids = []
    for i in row[1:]:
        if i in (EOS, PAD):
            break
        ids.append(int(i))
    return ids


preds = np.concatenate([greedy_decode(src_te[i:i + 250]) for i in range(0, N_TEST, 250)])
pred_ids = [clean(p) for p in preds]
gold_ids = [list(s[::-1]) for s in test_seqs]
correct = [p == g for p, g in zip(pred_ids, gold_ids)]
exact = float(np.mean(correct))
tok_acc = float(np.mean([
    sum(a == b for a, b in zip(p, g)) / len(g) for p, g in zip(pred_ids, gold_ids)]))

# accuracy by length
by_len = {}
for s, c in zip(test_seqs, correct):
    by_len.setdefault(len(s), []).append(c)

# ------------------------------------------------------------------ predictions table
lines = [
    "# Toy task: sequence reversal (held-out test set)\n",
    f"All {N_TEST} test sequences were **never seen during training**. "
    "Decoding is greedy (no beam search, no teacher forcing).\n",
    f"- **Exact-match accuracy:** {exact*100:.1f}% ({sum(correct)}/{N_TEST})",
    f"- **Per-token accuracy:** {tok_acc*100:.1f}%\n",
    "## Exact match by sequence length\n",
    "| length | sequences | exact match |", "|---:|---:|---:|",
]
for L in sorted(by_len):
    lines.append(f"| {L} | {len(by_len[L])} | {np.mean(by_len[L])*100:.1f}% |")

lines += ["\n## 25 random test examples\n",
          "| # | input | expected output | model output | |",
          "|--:|---|---|---|:-:|"]
for k, i in enumerate(rng.choice(N_TEST, 25, replace=False), 1):
    ok = "✅" if correct[i] else "❌"
    lines.append(f"| {k} | `{decode(test_seqs[i])}` | `{decode(gold_ids[i])}` "
                 f"| `{decode(pred_ids[i])}` | {ok} |")

failures = [i for i, c in enumerate(correct) if not c]
if failures:
    lines += [f"\n## All failures shown below ({len(failures)} total, first 15)\n",
              "| input | expected | model output |", "|---|---|---|"]
    for i in failures[:15]:
        lines.append(f"| `{decode(test_seqs[i])}` | `{decode(gold_ids[i])}` | `{decode(pred_ids[i])}` |")

with open(os.path.join(RESULTS, "toy_predictions.md"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ cross-attention heatmap
idx = next(i for i in range(N_TEST) if len(test_seqs[i]) == 8)
s = src_te[idx:idx + 1]
t = tgt_te[idx:idx + 1]
_, attn = model((s, t[:, :-1]), training=False, return_attention=True)
last = attn[-1][0].numpy()                        # (heads, tgt_len, src_len)

n_src = len(test_seqs[idx]) + 2
n_tgt = len(test_seqs[idx]) + 1                   # predictions incl. EOS
src_labels = ["<bos>"] + [LETTERS[i - 4] for i in test_seqs[idx]] + ["<eos>"]
tgt_labels = [LETTERS[i - 4] for i in gold_ids[idx]] + ["<eos>"]

heads = last.shape[0]
fig, axes = plt.subplots(1, heads, figsize=(3.1 * heads, 3.6))
for h in range(heads):
    axes[h].imshow(last[h, :n_tgt, :n_src], cmap="viridis", vmin=0, vmax=1)
    axes[h].set_xticks(range(n_src)); axes[h].set_xticklabels(src_labels, rotation=90, fontsize=8)
    axes[h].set_yticks(range(n_tgt)); axes[h].set_yticklabels(tgt_labels, fontsize=8)
    axes[h].set_title(f"head {h + 1}", fontsize=10)
    axes[h].set_xlabel("source (input)")
axes[0].set_ylabel("token being predicted")
fig.suptitle(f"Decoder cross-attention, last layer  |  input: {decode(test_seqs[idx])}", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "toy_cross_attention.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------ summary
summary = dict(
    task="reverse a sequence of letters (length 3-10)",
    seed=SEED, tensorflow=tf.__version__, config=CFG, parameters=int(n_params),
    train_sequences=N_TRAIN, test_sequences=N_TEST, epochs=EPOCHS, batch_size=BATCH,
    train_seconds=round(train_seconds, 1),
    final_train_loss=round(float(hist.history["loss"][-1]), 4),
    exact_match_pct=round(exact * 100, 2), token_accuracy_pct=round(tok_acc * 100, 2))
with open(os.path.join(RESULTS, "toy_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
