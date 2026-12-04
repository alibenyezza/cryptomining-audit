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

The team fills this table before the final submission, one line per design decision, so that each owner can say at the oral what they designed and what the AI tool drafted.

| Decision | Designed by | Drafted by AI, reviewed by |
|---|---|---|
| Research question and shortcut hypotheses H1–H3 | team | — |
| Deduplication before splitting; February validation; March read once | | |
| Behaviour view without ports; port references | | |
| Time-ordered CV, 24 h gap and session purge | | |
| AutoML v0.1 search space | | |

## Workload (hours, updated each week)

| Member | Week 1 | Week 2 | Week 3 | Week 4 |
|---|---|---|---|---|
| Y. Kharroubi | | | | |
| T. Archas | | | | |
| A. Ben Yezza | | | | |
