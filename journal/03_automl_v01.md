# 03_automl_v01

## Question / hypothesis

Which standard model family, feature set and hyperparameters give the best port-free detector on Dec–Jan, and does the gain over the baseline hold on February?

## Motivation

- **Sourcing strategy:** user (course step 2, "Implement your first autoML pipeline")
- **Source(s):** course guidelines, AutoML v0.1: "data preparation, feature engineering, model selection, hyperparameter optimization"; result of 02 (weak recall at 0.1% FPR).
- **Why this matters:** it gives the version 0.1 of the pipeline and the shortlist for week 3.

## Method

- **Files touched:** `src/cryptoaudit/pipeline.py` (`automl_pipeline`, `automl_space`, `ColumnSubset`).
- **Change versus baseline:** one Pipeline whose steps are searched by `RandomizedSearchCV` (40 configurations × 5 time folds, PR-AUC):
  - **Data preparation:** imputation by 0 with indicators, and optional scaling.
  - **Feature engineering:** 31 summary features, or the same plus the raw 30-packet sequences (sizes, directions, gaps).
  - **Feature selection:** none, or SelectKBest (ANOVA F) with k = 10 or 25.
  - **Model selection:** logistic regression, decision tree, random forest, histogram gradient boosting.
  - **Hyperparameters:** sampled within each family.
- **Cross-validation:** same as 01. The best of each family is then refitted on Dec–Jan and scored on February.
- **Out of scope for this experiment:** ports (by design), ensembles (04, version 0.2), 1D CNN (week 3).

## Risks / things that could invalidate the result

- Selection on the CV folds is optimistic; February is the check.
- A 200k-flow sample; 40 configurations do not cover the whole space.
- Tree models may exploit subnet artefacts in duration or flags (H2), to be tested by ablation in week 3.

## Status

- **State:** done
- **Approved by user on:** n/a (to be reviewed by the team)
- **Headline result:** best of each family, PR-AUC on the purged CV of Dec–Jan, then on February [session-bootstrap 95% CI]:

  | Family | CV | February |
  |---|---|---|
  | gradient boosting (120 features, lr 0.276, 300 iterations, 31 leaves) | 0.9998 ± 0.0003 | 0.980 [0.974, 0.985] |
  | random forest (31 features, depth 16, max_features 0.3) | 0.9997 ± 0.0005 | 1.000 |
  | decision tree (depth 12, min_samples_leaf 137) | 0.9945 ± 0.0050 | 0.999 |
  | logistic regression (120 features, C ≈ 1.08) | 0.9947 ± 0.0042 | 0.998 |

  - No configuration used automatic feature selection: SelectKBest never ranked first. The trees kept the missing packet positions as NaN.
  - The gradient boosting chosen by CV gives a probability of exactly 1.0 to 220 of the 18,711 benign February flows (`audit/03_automl_v01.py`). Its recall at 0.1% FPR on February is therefore 0.
  - These false alarms are long, low-traffic sessions, mostly on ports 443 and 8883 (MQTT over TLS): periodic keep-alive traffic that looks like a miner's pool connection.
- **Implication for next iteration:**
  - The CV cannot separate gradient boosting from random forest (difference 0.0001, below one standard deviation), but February shows that the boosting is overconfident.
  - Week 3: regularised boosting (smaller learning rate, early stopping on a time fold) and probability calibration.
  - Report the operating point with a frozen threshold (B3).
  - Add the keep-alive false alarms to the error analysis (M3/M4).
