# Toy task: sequence reversal (held-out test set)

All 1000 test sequences were **never seen during training**. Decoding is greedy (no beam search, no teacher forcing).

- **Exact-match accuracy:** 99.6% (996/1000)
- **Per-token accuracy:** 99.8%

## Exact match by sequence length

| length | sequences | exact match |
|---:|---:|---:|
| 3 | 99 | 99.0% |
| 4 | 111 | 100.0% |
| 5 | 129 | 99.2% |
| 6 | 158 | 100.0% |
| 7 | 146 | 100.0% |
| 8 | 115 | 100.0% |
| 9 | 124 | 99.2% |
| 10 | 118 | 99.2% |

## 25 random test examples

| # | input | expected output | model output | |
|--:|---|---|---|:-:|
| 1 | `a t m z x n i` | `i n x z m t a` | `i n x z m t a` | ✅ |
| 2 | `j e o h` | `h o e j` | `h o e j` | ✅ |
| 3 | `h g w t u` | `u t w g h` | `u t w g h` | ✅ |
| 4 | `i x o k a u` | `u a k o x i` | `u a k o x i` | ✅ |
| 5 | `q c n o h` | `h o n c q` | `h o n c q` | ✅ |
| 6 | `j t y c b e a` | `a e b c y t j` | `a e b c y t j` | ✅ |
| 7 | `f u a l r e q b` | `b q e r l a u f` | `b q e r l a u f` | ✅ |
| 8 | `p q j f h f o i` | `i o f h f j q p` | `i o f h f j q p` | ✅ |
| 9 | `q o r m z l u y l` | `l y u l z m r o q` | `l y u l z m r o q` | ✅ |
| 10 | `f l a k p u v e m a` | `a m e v u p k a l f` | `a m e v u p k a l f` | ✅ |
| 11 | `v u d f i q` | `q i f d u v` | `q i f d u v` | ✅ |
| 12 | `l d d j` | `j d d l` | `j d d l` | ✅ |
| 13 | `j l u w m e w p l` | `l p w e m w u l j` | `l p w e m w u l j` | ✅ |
| 14 | `g s h c n h` | `h n c h s g` | `h n c h s g` | ✅ |
| 15 | `j b c q p p` | `p p q c b j` | `p p q c b j` | ✅ |
| 16 | `o c s m` | `m s c o` | `m s c o` | ✅ |
| 17 | `b a s s u p j b l c` | `c l b j p u s s a b` | `c l b j p u s s a b` | ✅ |
| 18 | `g d o z k r l` | `l r k z o d g` | `l r k z o d g` | ✅ |
| 19 | `b z r p e x` | `x e p r z b` | `x e p r z b` | ✅ |
| 20 | `v w u` | `u w v` | `u w v` | ✅ |
| 21 | `y d c b b` | `b b c d y` | `b b c d y` | ✅ |
| 22 | `p s r i t h h b y b` | `b y b h h t i r s p` | `b y b h h t i r s p` | ✅ |
| 23 | `f j i` | `i j f` | `i j f` | ✅ |
| 24 | `w g r` | `r g w` | `r g w` | ✅ |
| 25 | `m y o u f g` | `g f u o y m` | `g f u o y m` | ✅ |

## All failures shown below (4 total, first 15)

| input | expected | model output |
|---|---|---|
| `h q z k p c c t t` | `t t c c p k z q h` | `t t c c c p k z h` |
| `k b q j j` | `j j q b k` | `j q b k` |
| `a a p` | `p a a` | `p a` |
| `z q j l w t t p q u` | `u q p t t w l j q z` | `u q p t t t w l j q` |
