Paired seed-by-seed differences (scenario − baseline, same seed), in points. Wins = seeds where the scenario scored higher. p = paired t-test.

**Does adding synthetic images help?**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 2 − 1 | mixed in, final layer | +0.38 ± 0.83 | 3/5 | 0.367 | +0.18 ± 0.60 | 2/5 | 0.534 |
| 3 − 1 | helper, final layer | +0.34 ± 0.26 | 4/5, 1 tied | 0.040 | +0.14 ± 0.44 | 3/5, 1 tied | 0.509 |
| 5 − 4 | mixed in, fine-tuning | +1.11 ± 1.97 | 7/10 | 0.107 | +0.35 ± 1.79 | 6/10 | 0.551 |
| 8 − 4 | helper, fine-tuning | +1.34 ± 0.40 | 10/10 | < 0.001 | +0.94 ± 0.20 | 10/10 | < 0.001 |

**Helper vs mixing**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 3 − 2 | synthetic, final layer | -0.03 ± 0.95 | 3/5 | 0.943 | -0.04 ± 0.96 | 3/5 | 0.926 |
| 8 − 5 | synthetic, fine-tuning | +0.23 ± 1.86 | 5/10 | 0.708 | +0.59 ± 1.82 | 6/10 | 0.335 |

**Synthetic vs augmented real images**

| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |
|---|---|---|---|---|---|---|---|
| 2A − 2 | mixed in, final layer | +1.49 ± 0.22 | 5/5 | < 0.001 | +2.14 ± 0.21 | 5/5 | < 0.001 |
| 5A − 5 | mixed in, fine-tuning | +5.43 ± 1.59 | 10/10 | < 0.001 | +6.05 ± 1.74 | 10/10 | < 0.001 |
