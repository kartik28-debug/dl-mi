# English–Hindi Neural Machine Translation using Transformers

A from-scratch implementation of the **Transformer architecture** for English-to-Hindi neural machine translation, based on the research paper *Attention Is All You Need* (Vaswani et al., 2017).

This project is an ongoing learning and research-oriented implementation. The objective is to understand the Transformer architecture at a deeper level by implementing its individual components, studying their mathematical foundations, and combining them into a complete encoder-decoder model.

## Research Reference

**Paper:** Attention Is All You Need

**Authors:** Ashish Vaswani et al. (2017)

**Paper:** https://arxiv.org/abs/1706.03762

The original paper introduced the Transformer architecture, replacing recurrence and convolutions with attention mechanisms.

## Project Overview

The project focuses on building an English-to-Hindi translation model using TensorFlow and the OPUS-100 parallel translation dataset.

The implementation covers:

- Text preprocessing and tokenization.
- Embedding layers and positional encoding.
- Scaled dot-product attention.
- Multi-head attention.
- Encoder and decoder architecture.
- Residual connections and layer normalization.
- Masking mechanisms.
- Model training and evaluation.
- Autoregressive text generation.

## Dataset and Tokenization

**Dataset:** [OPUS-100 English-Hindi](https://huggingface.co/datasets/Helsinki-NLP/opus-100)

The dataset contains parallel English-Hindi sentence pairs.

**Tokenizer:** SentencePiece BPE

- Shared English-Hindi vocabulary.
- Vocabulary size: 16,000.
- Special tokens: PAD, UNK, BOS and EOS.
- Maximum sequence length: 128 tokens.

A shared tokenizer is used to convert both languages into token IDs before feeding them into the model.

## Implementation Progress

The project has progressed from implementing individual Transformer components to assembling a complete encoder-decoder architecture.

### Implemented Components

- [x] Dataset loading and preprocessing.
- [x] SentencePiece BPE tokenizer.
- [x] Token IDs and special tokens.
- [x] Padding and sequence preparation.
- [x] Embedding layer.
- [x] Sinusoidal positional encoding.
- [x] Query, Key and Value projections.
- [x] Scaled dot-product attention.
- [x] Residual connections.
- [x] Layer normalization.
- [x] Position-wise feed-forward network.
- [x] Basic encoder block.
- [x] Padding and look-ahead masks.
- [x] Multi-head attention.
- [x] Encoder and decoder layers.
- [x] Complete Transformer model.
- [x] Teacher forcing.
- [x] Masked loss and accuracy.
- [x] Adam optimizer with Transformer learning-rate warmup.
- [x] Greedy decoding implementation.
- [x] BLEU evaluation pipeline.

*Implementation does not necessarily mean every component has been fully validated or optimized.*

## Current Model Configuration

The current implementation uses a reduced configuration to make experimentation more practical.

| Parameter | Value |
|---|---:|
| Encoder layers | 4 |
| Decoder layers | 4 |
| Model dimension | 256 |
| Attention heads | 8 |
| Feed-forward dimension | 1024 |
| Vocabulary size | 16,000 |
| Maximum sequence length | 128 |
| Dropout | 0.1 |
| Framework | TensorFlow |

## Learning Notes and Mathematical Derivations

Alongside the implementation, I have attached a PDF containing photographs of my handwritten notes.

These notes document my learning process and understanding of important Transformer concepts, including:

- Embeddings and positional encoding.
- Query, Key and Value.
- Scaled dot-product attention.
- Multi-head attention.
- Encoder architecture.
- Residual connections and normalization.

The PDF provides a record of the mathematical derivations and conceptual understanding behind the implementation.

**Attached file:** `Transformer_Notes.pdf`

## Current Challenges and Limitations

This project is still under development. Some of the areas I am currently working to understand, debug and improve include:

1. **Attention masking:** Understanding and validating the interaction between padding masks and look-ahead masks.
2. **Training efficiency:** Managing GPU memory consumption and reducing training time.
3. **Translation quality:** Improving the model's ability to generate contextually accurate Hindi translations.
4. **Model understanding:** Developing a deeper understanding of how encoder representations interact with decoder cross-attention during generation.
5. **Evaluation:** Analysing BLEU scores and identifying weaknesses through qualitative translation examples.

The current implementation should not be considered a production-ready translation system.

## Future Roadmap

My planned improvements include:

- [ ] Thoroughly validate all attention and masking operations.
- [ ] Improve the training pipeline and experiment with longer training.
- [ ] Analyse training and validation loss.
- [ ] Improve translation quality through hyperparameter experiments.
- [ ] Implement beam search decoding.
- [ ] Experiment with label smoothing.
- [ ] Explore weight sharing between embeddings and output projection.
- [ ] Implement efficient batching and length bucketing.
- [ ] Compare model performance against a pretrained translation model.
- [ ] Document experimental results and model limitations.

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Hugging Face Datasets
- SentencePiece
- SacreBLEU
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
dl-mi/
│
├── transformerfromscratch.ipynb
├── Transformer_Notes.pdf
└── README.md
```

## Acknowledgements

- Vaswani et al. for introducing the Transformer architecture.
- Hugging Face for providing access to the OPUS-100 dataset.
- The open-source TensorFlow and SentencePiece communities.

## Project Status

**Ongoing — Research, implementation and experimentation.**

This repository represents my ongoing effort to understand and implement the Transformer architecture from its mathematical foundations to a working English-Hindi translation pipeline.

I intend to continue improving the implementation, validating its components and documenting the experiments as I progress.

---

*This is a learning-oriented implementation, and the code, experiments and documentation will continue to evolve.*
