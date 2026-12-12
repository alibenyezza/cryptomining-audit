# 07_march_test

## Question / hypothesis

Do the February results hold on the March test file, read once? Does an alert threshold frozen in advance keep about 0.1% false positives on March?

## Method

- Models of 01-04, same configurations: port lookup (reference), baseline (logistic regression, C = 0.01), gradient boosting, random forest, soft voting. Trained on Dec–Jan exactly as for February.
- Alert threshold frozen before March is read: the 99.9th percentile of the benign scores on the last tuning fold (B3).
- March: deduplicated, sessions rebuilt the same way. Also scored without the flows that have a twin in the design file (AI_AUDIT flaw 1).
- Metrics: PR-AUC with 95% session-bootstrap interval, recall at 0.1% FPR (oracle, as in 01-06), recall and FPR with the frozen threshold.
- Train/March shift per behaviour feature, without the March labels: Cohen's d (difference of means / pooled standard deviation) (B4).
- Paired session bootstrap soft voting vs baseline on March, same resampled sessions for both models, 500 resamples (B5).

## Status

- **State:** done
- **Headline result:**

  | Model | March PR-AUC [95% CI] | recall@0.1%FPR (oracle) | recall, frozen threshold | FPR, frozen threshold |
  |---|---|---|---|---|
  | port lookup (reference) | 0.9853 [0.9815, 0.9885] | 0.975 | 0.976 | 24.3% |
  | baseline (logistic regression) | 0.9914 [0.9875, 0.9936] | 0.678 | 0.132 | 0.007% |
  | gradient boosting | 0.9991 [0.9974, 0.9999] | 0.991 | 0.992 | 0.119% |
  | random forest | 0.9988 [0.9979, 0.9994] | 0.981 | 0.978 | 0.078% |
  | soft voting | 0.9985 [0.9970, 0.9994] | 0.987 | 0.988 | 0.103% |

  658,644 March flows after deduplication (38.6% Miner); 651,461 without a twin in the design file, scores within 0.0004.
- **Reading:**
  - The port-free trees stay far above the baseline. With the frozen threshold, the forest and the soft voting stay close to 0.1% FPR and catch about 98% of the miners.
  - The baseline threshold is too strict on March (0.007% FPR, recall 0.13): its scores moved between the last tuning fold and March.
  - The port lookup fails with a frozen threshold: an unseen port gets the training prior (0.405), above the threshold (0.392), and 24.3% of benign March flows are on a port never seen in tuning.
  - The boosting, overconfident on February, behaves well on March: one more reason to keep the soft voting.
  - Shift: 6 of 31 features with |d| ≥ 0.2, largest 0.41 (dir_changes), then client_share and the gap statistics. March stays close to the training data.
  - Paired bootstrap: soft voting − baseline = 0.0072 [0.0056, 0.0096] in PR-AUC, no resample in favour of the baseline (p < 0.002).
  - March comes from the same pools and subnet: it confirms February, not generalisation to new pools (H3).
