# Reference paper

**Attention Is All You Need**
Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
Advances in Neural Information Processing Systems 30 (NeurIPS 2017)

- arXiv: <https://arxiv.org/abs/1706.03762>
- PDF:   <https://arxiv.org/pdf/1706.03762>

Save the PDF in this folder as `attention_is_all_you_need.pdf`.

## Where the paper maps to the code (`src/transformer.py`)

| Paper | Code |
|---|---|
| §3.2.1 Scaled dot-product attention | `scaled_dot_product_attention` |
| §3.2.2 Multi-head attention | `MultiHeadAttention` |
| §3.3 Position-wise feed-forward networks | `point_wise_ffn` |
| §3.4 Embeddings, scaled by √d_model | `Encoder`, `Decoder` |
| §3.5 Positional encoding | `positional_encoding` |
| §3.1 Encoder layer | `EncoderLayer` |
| §3.1 Decoder layer (masked self-attn + cross-attn) | `DecoderLayer`, `create_look_ahead_mask` |
| Figure 1: full architecture | `Transformer` |
| §5.3 Optimizer and warm-up schedule | `CustomSchedule` |

## BibTeX

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and
               Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}
```
