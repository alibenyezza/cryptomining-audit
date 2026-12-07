# 04_ensembles_v02

## Question / hypothesis

Do ensembles of the tuned models (bagging, soft voting, stacking) improve the port-free detector, in particular at a low false-alarm rate, over the best single model of 03?

## Motivation

- **Sourcing strategy:** user (Lab 6, part II: "apply grid search to establish the optimal configuration of your baseline models; apply ensemble models: Voting, Bagging or Stacking")
- **Source(s):**
  - Lab 6 part II.
  - Course step 3: "Combine several algorithms for ensemble learning decision making". We run it now as version 0.2.
  - Result of 03: the gradient boosting chosen by CV gives a probability of exactly 1.0 to 220 benign February flows.
- **Why this matters:** averaging different families could correct the overconfident scores of a single model.

## Method

- **Files touched:** `src/cryptoaudit/pipeline.py` (`tuned_models`).
- **Change versus previous experiment:**
  - **Bagging:** the tuned decision tree, bagged (n_estimators ∈ {20, 50}, max_samples ∈ {0.5, 1.0}, grid search on the time CV).
  - **Soft voting:** average of the probabilities of the logistic regression, the random forest and the gradient boosting.
  - **Stacking:** the same three, with a logistic regression on their out-of-fold probabilities (contiguous blocks).
- **Cross-validation:** same purged time CV; February as validation.
- **Out of scope for this experiment:** new base models; threshold freezing (B3).

## Risks / things that could invalidate the result

- Stacking: the out-of-fold predictions inside the tuning set come from models trained on both earlier and later blocks. This is mild temporal optimism, but only inside the training data.
- The base configurations were chosen on the same CV folds (selection optimism).

## Status

- **State:** done
- **Approved by user on:** n/a (to be reviewed by the team)
- **Headline result:**
  - Bagging grid: 50 trees on full bootstrap samples is best (CV 0.9960 against 0.9945 for the single tree).
  - PR-AUC on the purged CV, then on February [session-bootstrap 95% CI], with the recall at 0.1% FPR on February (oracle threshold):

  | Ensemble | CV | February | Feb recall |
  |---|---|---|---|
  | bagging of the tuned tree | 0.9960 ± 0.0045 | 0.9994 [0.9992, 0.9996] | 0.981 |
  | soft voting (logreg, forest, boosting) | 0.9995 ± 0.0007 | 0.9999 [0.9998, 0.9999] | 0.998 |
  | stacking (same three, logistic meta-model) | 0.9997 ± 0.0004 | 0.9999 [0.9999, 1.0000] | 0.998 |

  - Averaging with the forest and the logistic regression removes the overconfidence of the boosting: the February recall at 0.1% FPR goes from 0 (boosting alone) to 0.998.
  - The stacking is 7 times slower to fit than the voting for no measurable gain.
- **Implication for next iteration:**
  - On CV alone, stacking and the random forest are tied (0.9997). Soft voting is the cheaper ensemble.
  - None of these scores says what the models use. The ablations (B1) and held-out ports (B2) come before any further tuning.
  - Candidate finalists for week 3: random forest, soft voting.
- **Step 3 update:** stacking removed, its inner KFold split sessions (AI_AUDIT, flaw 11). Bagging and soft voting scores unchanged after re-running.
