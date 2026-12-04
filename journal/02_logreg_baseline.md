# 02_logreg_baseline

## Question / hypothesis

How well does a simple, interpretable linear model on the behaviour view (no port) detect mining flows, and which regularisation does it need?

## Motivation

- **Sourcing strategy:** user (specification Section 6, "Baseline strategy")
- **Source(s):** "a class-weighted, L2-regularised logistic regression on the behaviour view, in a scikit-learn Pipeline (log of counters, standardisation): simple, fast, interpretable and port-free."
- **Why this matters:** the course requires a justified baseline before any advanced model.

## Method

- **Files touched:** `src/cryptoaudit/features.py` (`summary_features`), `src/cryptoaudit/pipeline.py` (`logistic_baseline`).
- **Change versus baseline:**
  - 31 behaviour features, built row by row before the split.
  - Pipeline: imputation by 0 with missing indicators, then `StandardScaler`, then `LogisticRegression(L2)`. The imputer and scaler are fitted inside each training fold.
  - Grid search over C ∈ {0.001, …, 100} and class_weight ∈ {None, balanced}, scored by PR-AUC on the time-ordered CV.
- **Cross-validation:** same as 01.
- **Out of scope for this experiment:** decision threshold for the alert rule (set later on the last tuning fold).

## Risks / things that could invalidate the result

- The best C is chosen on the same folds that report the CV score (mild optimism). February is the unbiased check.
- Duration, flags and packet sizes may still encode the benign subnet (H2); this is not tested here.

## Status

- **State:** done
- **Approved by user on:** n/a (to be reviewed by the team)
- **Headline result:**
  - Session-purged protocol. PR-AUC 0.991 ± 0.005 (CV); 0.997 [0.995, 0.998] on February (session bootstrap).
  - Recall at 0.1% FPR (oracle threshold, upper bound): 0.54 ± 0.28 (CV), 0.73 on February.
  - The score plateaus from C = 0.1 (best mean: C = 100, 0.9925). Refit rule: the most regularised setting within one standard error of the best, so C = 0.01 with balanced weights (0.9914).
  - Class weighting changes PR-AUC by less than 0.001.
  - Largest coefficients: mean and maximum client packet size, byte ratio, mean server packet size, client share.
- **Implication for next iteration:**
  - PR-AUC is high but recall at a usable false-alarm rate is weak and unstable.
  - Non-linear models (03) should be judged first on that operating point, not on PR-AUC alone.
