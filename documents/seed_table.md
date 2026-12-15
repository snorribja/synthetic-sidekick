Paired seed-by-seed differences (scenario − baseline, same seed), in points. Wins = seeds where the scenario scored higher. p = paired t-test.

**Does adding synthetic images help?**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 2 − 1 | mixed in, final layer | +0.38 ± 0.83 | 3/5 | 0.367 | +0.18 ± 0.60 | 2/5 | 0.534 |
| 3 − 1 | helper, final layer | +0.34 ± 0.26 | 4/5, 1 tied | 0.040 | +0.14 ± 0.44 | 3/5, 1 tied | 0.509 |
| 5 − 4 | mixed in, fine-tuning | +1.11 ± 1.97 | 7/10 | 0.107 | +0.35 ± 1.79 | 6/10 | 0.551 |
| 8 − 4 | helper, fine-tuning | +1.34 ± 0.40 | 10/10 | < 0.001 | +0.94 ± 0.20 | 10/10 | < 0.001 |
| 7 − 6 | added to the zero-shot helper | +0.05 ± 1.72 | 3/5 | 0.949 | -0.73 ± 1.73 | 3/5 | 0.395 |

**Helper vs mixing**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 3 − 2 | synthetic, final layer | -0.03 ± 0.95 | 3/5 | 0.943 | -0.04 ± 0.96 | 3/5 | 0.926 |
| 8 − 5 | synthetic, fine-tuning | +0.23 ± 1.86 | 5/10 | 0.708 | +0.59 ± 1.82 | 6/10 | 0.335 |
| 3C − 2A | augmented, final layer | -0.57 ± 1.21 | 2/5 | 0.353 | -0.61 ± 1.29 | 2/5 | 0.350 |
| 8C − 5A | augmented, fine-tuning | -3.51 ± 1.79 | 0/10 | < 0.001 | -3.60 ± 2.09 | 0/10 | < 0.001 |
| 3CS − 2AS | augmented + synthetic, final layer | +0.70 ± 0.65 | 5/5 | 0.075 | +0.65 ± 0.42 | 5/5 | 0.026 |
| 8CS − 5AS | augmented + synthetic, fine-tuning | -3.40 ± 1.80 | 0/10 | < 0.001 | -3.26 ± 1.50 | 0/10 | < 0.001 |

**Augmentation vs synthetic**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 2A − 2 | mixed in, final layer | +1.49 ± 0.22 | 5/5 | < 0.001 | +2.14 ± 0.21 | 5/5 | < 0.001 |
| 5A − 5 | mixed in, fine-tuning | +5.43 ± 1.59 | 10/10 | < 0.001 | +6.05 ± 1.74 | 10/10 | < 0.001 |
| 3C − 3 | helper, final layer | +0.96 ± 1.60 | 4/5 | 0.250 | +1.57 ± 1.67 | 4/5 | 0.103 |
| 8C − 8 | helper, fine-tuning | +1.69 ± 1.18 | 10/10 | 0.001 | +1.86 ± 1.09 | 10/10 | < 0.001 |
| 7A − 7 | zero-shot helper | +1.45 ± 1.14 | 4/5 | 0.047 | +2.34 ± 1.01 | 5/5 | 0.007 |

**Synthetic on top of augmentation**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 2AS − 2A | mixed in, final layer | +0.45 ± 0.55 | 3/5, 1 tied | 0.140 | -0.37 ± 0.51 | 2/5 | 0.186 |
| 5AS − 5A | mixed in, fine-tuning | +0.41 ± 1.13 | 6/10 | 0.277 | +0.09 ± 0.94 | 6/10 | 0.762 |
| 3AS − 2A | augmented mixed, synthetic helper, final layer | +0.00 ± 0.00 | 0/5, 5 tied | — | +0.00 ± 0.00 | 0/5, 5 tied | — |
| 3CS − 3C | added to the augmented helper, final layer | +1.72 ± 1.11 | 5/5 | 0.026 | +0.90 ± 1.16 | 5/5 | 0.160 |
| 8CS − 8C | added to the augmented helper, fine-tuning | +0.53 ± 1.14 | 6/10 | 0.176 | +0.44 ± 1.18 | 6/10 | 0.274 |
