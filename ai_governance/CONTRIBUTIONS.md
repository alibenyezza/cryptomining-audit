# CONTRIBUTIONS

Group CCC1: Youssef Kharroubi, Théotime Archas, Ali Ben Yezza. The project has 3 owned modules plus one evaluation module shared by the three of us (see the specification, Table 4).

## Ownership matrix

| Module | Owner | Files (step 2) | Planned for weeks 3–4 |
|---|---|---|---|
| M1 Data and audit | Y. Kharroubi | `src/cryptoaudit/data.py`, `src/cryptoaudit/features.py`, `data/eda.py`, `data/eda.md`, `experiments/01_references.py` | train/March shift (effect sizes), duplicate analysis on March, labelling method [thesis 2.3–2.4] |
| M2 Models | A. Ben Yezza | `src/cryptoaudit/pipeline.py`, `experiments/02_logreg_baseline.py`, `experiments/03_automl_v01.py`, `experiments/04_ensembles_v02.py` | tree models and LightGBM on both views, thresholds on the last tuning fold |
| M3 Generalisation | T. Archas | `tests/` (leakage guards and smoke tests), `audit/` | held-out mining ports, March without twins, 1D CNN, feature importance |
| M4 Evaluation (shared) | all three | `src/cryptoaudit/evaluate.py`: time-ordered CV and metrics (Ben Yezza), bootstrap intervals (Ben Yezza), fold description (Kharroubi), report checks (Archas) | paired bootstrap tests, error analysis on held-out ports |

The report and the governance files are written together. Each member writes at least one entry in PROMPT_LOG.md and one in AI_AUDIT.md.

## Who designed what

| Decision | Designed by | Checked by |
|---|---|---|
| Research question and hypotheses H1–H3 | all three | — |
| Deduplication, February validation, March used once | Youssef | Ali |
| Behaviour view without ports | Youssef | Théotime |
| Time-ordered CV with session purge | Ali | Théotime, Youssef |
| Testing the models and AutoML v0.1 search space | Ali, Théotime | Youssef |
| Leakage checks (tests, AI_AUDIT) | all three | all three |

## Who did what, step by step

The important choices of each step were discussed by the three of us.

| Step | Work | Done by | Pushed by |
|---|---|---|---|
| 2 | data preparation, baseline, AutoML v0.1, ensembles v0.2 | all three, see the ownership matrix | A. Ben Yezza, in one commit for the whole group |
| 3 | held-out ports (`05`), 1D CNN (`06`), step 3 report | T. Archas, reviewed by A. Ben Yezza and Y. Kharroubi | T. Archas |
| 3 | HTML presentation | A. Ben Yezza | A. Ben Yezza |
| 4 | March test (`07`), ablations (`08`), final report, last slide | T. Archas, reviewed by A. Ben Yezza and Y. Kharroubi | T. Archas |

LightGBM was in the first plan, but we already had a gradient boosting of the same family (scikit-learn's `HistGradientBoostingClassifier`). We preferred to spend the time on a really different model that could bring something new, the 1D CNN (`06`).
