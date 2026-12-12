# 08_ablations

## Question / hypothesis

Without ports, which behaviour features carry the signal (H2, objective O1)? Step 2 suspected the duration: 84% of Miner flows last 295 to 330 s (exporter timeout).

## Method

- Model: the tuned random forest of 03, on the 31 summary features (no port).
- Five groups covering the 31 features: duration (1), flags (9: TCP flag bits + psh_share), directions (3: first_dir, client_share, dir_changes), sizes (14: byte and packet counters, ratios, packet lengths, ppi_n), timing (4: gap statistics).
- Trained on Dec–Jan with one group removed, then with one group only; scored on February (diagnosis only, no choice is made from it).
- Metrics: PR-AUC with 95% session-bootstrap interval, recall at 0.1% FPR (oracle, as in 01-06).

## Status

- **State:** done
- **Headline result:**

  | Features | Number | Feb PR-AUC [95% CI] | Feb recall@0.1%FPR |
  |---|---|---|---|
  | all 31 features | 31 | 1.0000 [1.0000, 1.0000] | 0.998 |
  | without duration | 30 | 1.0000 [0.9999, 1.0000] | 0.998 |
  | without flags | 22 | 1.0000 [0.9999, 1.0000] | 0.998 |
  | without directions | 28 | 1.0000 [1.0000, 1.0000] | 0.998 |
  | without sizes | 17 | 0.9995 [0.9992, 0.9997] | 0.968 |
  | without timing | 27 | 1.0000 [1.0000, 1.0000] | 0.998 |
  | duration only | 1 | 0.8504 [0.8231, 0.8738] | 0.026 |
  | flags only | 9 | 0.8789 [0.8534, 0.8998] | 0.032 |
  | directions only | 3 | 0.9565 [0.9414, 0.9678] | 0.019 |
  | sizes only | 14 | 1.0000 [0.9999, 1.0000] | 0.997 |
  | timing only | 4 | 0.9912 [0.9890, 0.9932] | 0.794 |

- **Reading:**
  - The sizes alone are enough (recall 0.997), and removing them is the only change that lowers the recall (0.998 → 0.968).
  - The duration alone is not enough (0.026) and removing it changes nothing: the step 2 suspicion does not hold.
  - The other groups are redundant with the sizes. Coherent with the baseline, whose largest coefficients are client packet sizes (02).
  - H2 holds, mostly through the sizes. With 05 (held-out ports), what the sizes describe is the known pools, not mining in general.
