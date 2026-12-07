# Transformer from Scratch: English → Hindi Translation

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kartik28-debug/dl-mi/blob/main/transformerfromscratch.ipynb)

A complete **encoder-decoder Transformer** implemented from scratch in TensorFlow/Keras, following
[*Attention Is All You Need* (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762), with no use of
`tf.keras.layers.MultiHeadAttention` or any prebuilt Transformer. The target task is **English → Hindi machine translation** on
[OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (534k training pairs).

The model is verified by **15 unit tests** and a **reproducible sanity experiment**
(99.6% exact-match on held-out data, with an attention heatmap showing it learned the right alignment).
See [Verification](#verification).

---

## What is implemented

| Component | Details |
|---|---|
| Tokenisation | Shared English+Hindi SentencePiece BPE, 16k vocab |
| Positional encoding | Sinusoidal, sliced to the sequence length, so any length ≤ `max_len` works |
| Attention | Scaled dot-product, **multi-head** (split / merge heads, output projection `W_O`) |
| Masks | Padding mask + look-ahead (causal) mask, combined in the decoder |
| Encoder | N × (multi-head self-attention → Add&Norm → FFN → Add&Norm), dropout |
| Decoder | N × (masked self-attention → **cross-attention** → FFN), each with Add&Norm, dropout |
| Output | Linear projection to vocabulary logits |
| Training | Teacher forcing, padding-masked cross-entropy, Adam (β₂=0.98, ε=1e-9) with the paper's warm-up LR schedule |
| Inference | Batched greedy decoding, BLEU via `sacrebleu` |

```mermaid
flowchart LR
    A[English token ids] --> B[Embedding x sqrt d_model + positional encoding]
    B --> C[Encoder x N<br/>self-attention + FFN]
    D[Hindi ids, shifted right] --> E[Embedding x sqrt d_model + positional encoding]
    E --> F[Decoder x N<br/>masked self-attention<br/>cross-attention + FFN]
    C -- keys, values --> F
    F --> G[Linear to vocab]
    G --> H[Softmax: next Hindi token]
```

## Repository structure

```
.
├── transformerfromscratch.ipynb   # step-by-step build-up + En→Hi training (Colab-ready)
├── src/transformer.py             # clean, importable model code (same code as the notebook)
├── tests/test_transformer.py      # 15 unit tests
├── scripts/run_toy_experiment.py  # reproducible sanity experiment -> results/
├── results/                       # logs, plots and predictions from the experiments
├── paper/                         # reference paper + citation
├── requirements.txt
└── LICENSE
```

## Quick start

```bash
git clone https://github.com/kartik28-debug/dl-mi.git
cd dl-mi
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                       # run the unit tests (~5 s)
python scripts/run_toy_experiment.py   # reproduce the results below (~3 min on CPU)
```

To train the English→Hindi model, open `transformerfromscratch.ipynb` (locally or via the Colab badge above;
a GPU runtime is recommended) and run all cells.

Use the model in your own code:

```python
from src.transformer import Transformer

model = Transformer(num_layers=4, d_model=256, num_heads=8, d_ff=1024,
                    vocab_size=16000, max_len=128, dropout_rate=0.1)
logits = model((src_ids, tgt_in_ids), training=False)        # (batch, tgt_len, vocab)
```

---

## Verification

### 1. Unit tests: `results/pytest_output.txt`

All **15 tests pass**. They target the parts of a Transformer that are easiest to get subtly wrong:

- masks have the right shape and values (1 = blocked)
- attention weights sum to 1 and future positions receive ~0 weight
- **padding invariance**: adding extra `<pad>` tokens to the source does not change the output
- **causality**: changing future target tokens does not change earlier predictions
- works for variable sequence lengths; dropout is only active in training mode
- the loss and accuracy ignore padding; the LR schedule warms up then decays

### 2. Sanity experiment: learn to reverse a sequence

A Transformer can only solve this if self-attention, cross-attention, masking and teacher forcing all work, and it trains in minutes on a CPU.

```
input : s i o d n a n l      →      output: l n a n d o i s
```

| | |
|---|---|
| Train / test sequences | 20,000 / 1,000 (test sequences **never seen in training**) |
| Sequence length | 3–10 letters (so padding is exercised) |
| Model | 2 layers, d_model 64, 4 heads, d_ff 128 (173k parameters) |
| Decoding | greedy |
| **Exact-match accuracy** | **99.6%** (996 / 1000) |
| **Per-token accuracy** | **99.8%** |

Full table of examples and **all failures**: [`results/toy_predictions.md`](results/toy_predictions.md)

| input | expected | model output | |
|---|---|---|:-:|
| `a t m z x n i` | `i n x z m t a` | `i n x z m t a` | ✅ |
| `j e o h` | `h o e j` | `h o e j` | ✅ |
| `f u a l r e q b` | `b q e r l a u f` | `b q e r l a u f` | ✅ |
| `q o r m z l u y l` | `l y u l z m r o q` | `l y u l z m r o q` | ✅ |
| `f l a k p u v e m a` | `a m e v u p k a l f` | `a m e v u p k a l f` | ✅ |

**Training curves** (`results/toy_training_log.csv`)

![Training loss and accuracy](results/toy_loss_curve.png)

**What the decoder learned to look at.** To produce each output token, cross-attention focuses on the matching input token,
so the pattern is an anti-diagonal, exactly what reversal requires.

![Cross-attention heatmap](results/toy_cross_attention.png)

Everything above is regenerated by `python scripts/run_toy_experiment.py` (seeded; headline numbers in
[`results/toy_summary.json`](results/toy_summary.json)).
Tested with Python 3.12, TensorFlow 2.22 / Keras 3.

---

## English → Hindi training

Model configuration used in the notebook (smaller than the paper's base model so it trains in reasonable time):

| Hyper-parameter | Value | Paper (base) |
|---|---|---|
| Layers (encoder / decoder) | 4 | 6 |
| `d_model` | 256 | 512 |
| Attention heads | 8 | 8 |
| `d_ff` | 1024 | 2048 |
| Dropout | 0.1 | 0.1 |
| Max sequence length | 128 | n/a |
| Vocabulary | 16,000 (shared BPE) | 37,000 (BPE, en-de) |
| Optimiser | Adam, warm-up 4000 | Adam, warm-up 4000 |

## Roadmap

- [x] Encoder, decoder, multi-head attention, masks, positional encoding
- [x] Unit tests and reproducible sanity experiment
- [ ] Train on full OPUS-100 en-hi and report test BLEU
- [ ] Label smoothing and beam search
- [ ] Weight tying (shared embedding / output projection)
- [ ] Standalone `train.py` / `translate.py` CLI

## Limitations

- Greedy decoding only (no beam search), and no key/value caching, so inference is slower than it could be.
- Post-LayerNorm architecture as in the original paper; it needs the warm-up schedule to train stably.
- The En→Hi model is a reduced-size version of the paper's base model; translation quality on OPUS-100 will be
  below published large-scale systems.

## References

- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) (copy in [`paper/`](paper/))
- B. Zhang et al. *Improving Massively Multilingual Neural Machine Translation and Zero-Shot Translation.* ACL 2020 (OPUS-100).
- T. Kudo, J. Richardson. *SentencePiece.* EMNLP 2018 (System Demonstrations).
- M. Post. *A Call for Clarity in Reporting BLEU Scores.* WMT 2018 (`sacrebleu`).

## License

MIT, see [LICENSE](LICENSE).
