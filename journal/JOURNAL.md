# JOURNAL

## Status

- **Project / dataset:** CESNET-MINER22, binary classification of TCP flows (Miner = 1 / Other = 0), shortcut audit
- **Goal:** a port-free detector whose score on held-out ports and on March is explained by mining behaviour, with the share due to dataset artefacts measured
- **Last experiment:** 08_ablations - done (2026-12-12)
- **Last result:** March (read once): soft voting PR-AUC 0.9985, 98.8% of miners at 0.10% FPR with a threshold frozen in advance, but on the known pools; without ports the signal comes mostly from the sizes (H2)

- **Workspace decisions** (immutable unless the team pivots):
  - tabular library: pandas - recorded: 2026-12-03
  - env manager: pip+venv (Python 3.13) - recorded: 2026-12-03
  - agent feature: not installed - recorded: 2026-12-03
  - optional features: none - recorded: 2026-12-03
  - package name (`src/cryptoaudit/`): cryptoaudit - recorded: 2026-12-03
  - skore mode: local (`reports/`) - recorded: 2026-12-03
  - skore hub workspace: n/a - recorded: 2026-12-03
  - skore mlflow tracking uri: n/a - recorded: 2026-12-03
  - student prior: comfortable - recorded: 2026-12-03
  - CV splitter family: TimeSeriesSplit (5 folds, one-day gap) on Dec–Jan, February as validation, March as test read once - recorded: 2026-12-03
  - CV splitter family, revised: `PurgedTimeSplit` (5 forward-chaining folds, 24 h time gap, sessions purged), same blocks; reason: AI_AUDIT flaw 8 - recorded: 2026-12-03
  - pipeline style: plain scikit-learn `Pipeline` (no skrub DataOps), because the oral asks each owner to explain every library call; skrub is used for the EDA reports - recorded: 2026-12-03
  - sample for searches: 200,000 deduplicated flows, time-ordered random sample, seed 42 - recorded: 2026-12-03

## Data understanding (EDA)

- **Status:** done - 2026-12-03
- **Summary:**
  - 2,024,903 flows (Dec 2021–Feb 2022), 34.3% Miner. 41.3% of rows repeat an earlier flow: 1,189,505 remain after deduplication, 40.9% Miner.
  - On Dec–Jan, 15 destination ports with more than 90% Miner share carry 98.0% of Miner flows (circular with the labelling rule).
  - Source ports below 1024 appear only in Other flows (single benign subnet).
  - Long connections are cut into 300 s flows: 49% of Miner flows sit in sessions longer than 24 h (sessions = same port pair, < 1 h of silence).
- **Report:** [data/eda.md](../data/eda.md)

## History

| Stem | Intent (one line) | Status | Headline result | Design note |
|---|---|---|---|---|
| `01_references` | majority prior, port lookup and port rule (shortcut floor) | done | port lookup PR-AUC 0.986 ± 0.010 (CV), 0.995 Feb; dummy 0.398 | [design note](01_references.md) |
| `02_logreg_baseline` | tuned L2 logistic regression, behaviour view without ports | done | C = 0.01 (1-SE rule): PR-AUC 0.991 ± 0.005 (CV), 0.997 Feb; recall@0.1%FPR 0.54 ± 0.28 (oracle) | [design note](02_logreg_baseline.md) |
| `03_automl_v01` | randomized search over features, selection, model family, hyperparameters | done | HGB 0.9998 (CV) but 0.980 Feb (220 benign flows scored 1.0); RF 0.9997 / 1.000 | [design note](03_automl_v01.md) |
| `04_ensembles_v02` | bagging and soft voting of the tuned models (Lab 6, version 0.2; stacking removed in step 3, AI_AUDIT flaw 11) | done | soft voting 0.9995 (CV), 0.9999 Feb, recall@0.1%FPR Feb 0.998 | [design note](04_ensembles_v02.md) |
| `05_heldout_ports` | port-free forest trained without the miners of one port, recall on that port (H3) | done | recall 0.94-1.00 on 4444, 14444, 443, 0.87 on 5555, collapses to 0.03 on 3333 | [design note](05_heldout_ports.md) |
| `06_cnn1d` | 1D CNN on the first 30 packets (outside the course, Wang et al. 2017) | done | PR-AUC 0.9993 Feb (forest 1.0000, baseline 0.9965); collapses on held-out 3333 like the forest (0.027) | [design note](06_cnn1d.md) |
| `07_march_test` | single test on March: frozen threshold, train/March shift, paired bootstrap vs baseline | done | soft voting PR-AUC 0.9985, recall 0.988 at 0.103% FPR (frozen); shift small (max \|d\| 0.41); +0.0072 vs baseline, p < 0.002 | [design note](07_march_test.md) |
| `08_ablations` | port-free forest with one feature group removed / one group only (H2) | done | sizes alone: recall 0.997; duration alone: 0.026; without sizes: 0.968 | [design note](08_ablations.md) |

## Backlog

| # | Item | Source |
|---|---|---|
| B2 | Held-out mining ports: train without some port groups, measure recall on them (H3) - done in 05 | spec O3 |
| B3 | Alert threshold for 0.1% FPR set on the last tuning fold, then frozen - done in 07 | spec O4 |
| B4 | Train/March covariate shift (effect sizes per feature), without reading March labels - done in 07 | spec Section 7 |
| B5 | Paired bootstrap test best port-free model vs baseline - done in 07 (soft voting) | spec O5 |
| B6 | 1D CNN on the 30-packet sequences (Wang et al. 2017) - done in 06, on the full tuning set (no sample needed) | spec Section 6 |
| B7 | LightGBM on both views - not done: same family as the gradient boosting of 03, we tried a 1D CNN instead (06) | spec Section 6 |
