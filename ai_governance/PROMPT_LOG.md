# PROMPT_LOG

High-stakes interactions with generative AI tools (4–6 entries, at least one per member). Each entry shows the first, vague prompt, what went wrong with its output, the constrained prompt that replaced it, and what we kept after checking.

Tools used: Claude (Anthropic) through Claude Code and claude.ai; IBM Bob was used only during the hackathon, not in this project.

---

## Entry 1 — Evaluation protocol for the dataset choice (week 1)

- **Author:** A. Ben Yezza
- **Decision at stake:** data leakage prevention, choice of the evaluation split.
- **Prompt v1 (bare, paraphrased from the session, in French):** "Check whether CESNET-MINER22 is a good dataset for us and show what a model scores on it."
- **What went wrong:**
  - The tool trained on the design file and scored on the March evaluation file, the very file the dataset authors keep as the test set.
  - Its "preliminary" F1 scores (for example 0.999 for a gradient-boosted model) were then written into our draft specification.
  - Looking at the test month during week 1 is test-set reuse (see AI_AUDIT, flaw 1).
- **Prompt v2 (constrained):**
  > Dataset: CESNET-MINER22, design file only (`decrypto_dataset_design.csv`, 2,024,903 TCP flows, 14 Dec 2021 – 10 Feb 2022). Do not open the evaluation file (March 2022): it is the final test set.
  > Schema: 16 columns; target LABEL, Miner = 1 / Other = 0; PPI_* are arrays of the first 30 packets; TIME_FIRST/TIME_LAST are timestamps and must not be features.
  > Leakage boundaries: remove duplicate flows (same content once timestamps and source port are ignored) before any split; train on Dec–Jan and validate on February; fit every statistic (scaler, port shares) on the training part only.
  > Assumptions to check: class balance per month; how many February flows have a twin in Dec–Jan.
  > Report F1, PR-AUC and recall at 0.1% false positives, and list what could make these numbers optimistic.
- **Outcome kept:**
  - Scores recomputed on Dec–Jan → February after deduplication (`week1/design_dedup.py`). Port lookup alone: F1 0.995.
  - The specification now says that March is used once, in week 4.

## Entry 2 — Step 2 pipeline: preprocessing, baseline and AutoML v0.1 (week 2)

- **Author:** A. Ben Yezza
- **Decision at stake:** feature engineering and leakage prevention, cross-validation design, metric choice, hyperparameter tuning.
- **Prompt v1 (bare, paraphrased):** "Here is our specification and the step 2 instructions; build the step 2 for our project."
- **What went wrong:**
  - A first plan written by an AI assistant proposed `StratifiedKFold(shuffle=True)` and `train_test_split(stratify=y)`.
  - The same plan suggested describing the class balance of "each file", the March test file included.
  - A first draft of the deduplication dropped every duplicate group whose copies had conflicting labels, which uses labels from future validation folds.
  - See AI_AUDIT, flaws 6 to 9.
- **Prompt v2 (constrained):**
  > Data schema: as in entry 1; label y = 1 for Miner; DST_PORT and SRC_PORT are shortcut columns and stay out of the behaviour view.
  > Leakage boundaries: March is never read in step 2. Deduplicate on content (without using the label), keep the earliest copy. Tuning set = Dec–Jan, validation = February (one day gap), CV = TimeSeriesSplit on rows sorted by start time with a one-day gap, no shuffling, no stratification. Row-wise features may be computed before the split; imputation, scaling, feature selection and port statistics must sit inside the scikit-learn Pipeline.
  > Assumptions: imbalance (34% Miner) → PR-AUC as the main metric, plus recall at 0.1% FPR, F1 and MCC; flows of the same host are not independent → per-flow bootstrap intervals are optimistic, say so; correlated features → L2 regularisation, and selection inside the search.
  > Fallbacks: if a model does not finish on the full table, tune on a time-ordered random sample and state its size; if the behaviour view collapses without ports, report it as a finding.
  > Baseline: L2 logistic regression; tune C and class_weight by grid search on the time CV; references: majority prior and destination-port rule.
- **Outcome kept:** `src/cryptoaudit/`, experiments 01–03, the leakage tests in `tests/test_protocol.py`. All of it was reviewed line by line by the module owners (CONTRIBUTIONS.md).

## Entry 3 — First EDA of the design file (week 1)

- **Author:** Y. Kharroubi
- **Decision at stake:** data schema and class balance, which drive the metric choice.
- **Prompt v1 (bare, paraphrased, in French):** "Give me the code to load the dataset and get the numbers for the specification."
- **What went wrong:** the generated code assumed a column named `LABEL` and crashed (`KeyError: 'LABEL'`): the CSV columns carry a type prefix from the capture tool (`string LABEL`, `uint64 BYTES`...). The same draft also assumed a small Miner minority (AI_AUDIT, flaw 10).
- **Prompt v2 (constrained, paraphrased):** I sent back the real column list printed by `train.columns.tolist()` and asked for the class counts and proportions, missing values and exact duplicates computed on the design file only, without opening the March file.
- **Outcome kept:** column names stripped of their type prefix; 2,024,903 rows, 16 columns, no missing values, 3,429 exact duplicates, 34.3% Miner. These figures went into the specification and were later superseded by the content-based deduplication of `data.py`.

## Entry 4 — Measuring a leak inside the stacking (week 2)

- **Author:** T. Archas
- **Decision at stake:** data leakage check on the ensembles of step 2, and whether the measured numbers can be trusted.
- **Prompt v1 (bare, in French, paraphrased and grouped from several messages; the context had been given earlier in the same session):**
  > Context: we work on cryptomining detection in network flows (CESNET-MINER22). In `experiments/04_ensembles_v02.py`, the stacking uses `KFold(5, shuffle=False)` to train its meta-model. We think there may be a leak, because long mining sessions are cut into 300 s flows and can sit on both sides of a block.
  > What is the simplest fix for this leak? Can you measure it? I may have the dataset in my old project folder; if not, can you download it?
- **What went wrong:**
  - The dataset was not on the machine, so it was downloaded from Zenodo and rebuilt with `python -m cryptoaudit.data`.
  - The first measurement was wrong without any error. With pandas 3.0.6 (the version pinned in `requirements.txt`), dates are read in microseconds, while `data.py` divides by 1e9 as if they were nanoseconds. Every date fell in January 1970: 200,000 tuning flows instead of 163,223, February empty, wrong sessions.
- **Prompt v2 (in French, paraphrased and grouped from several messages):**
  > Same context, plus: the first measurement is not reliable. The tuning set had 200,000 flows instead of the 163,223 of the report, because pandas 3 reads dates in microseconds and `data.py` divides by 1e9.
  > Did you manage to measure the leak? Clone the repository on my machine, and if you rebuild the data, watch out for the pandas microseconds / nanoseconds error.
- **What still went wrong:** the dates were now watched, but the prompt did not say which numbers to check, nor what to do if the leak turned out to be zero.
- **Prompt v3 (constrained: schema, leakage boundaries, checks, fallback; in French, translated):**
  > Context: we want to know if the stacking of `experiments/04_ensembles_v02.py` leaks. It builds the predictions of its meta-model with `KFold(5, shuffle=False)` on the tuning set, and our long mining sessions could sit on both sides of a block.
  > What I ask: for each of the 5 blocks, measure the share of flows whose session also appears in the training part. Give the total, then Miner and Other separately.
  > Data: only the design file (`data/processed/design.parquet`, 2,024,903 flows from 14/12/2021 to 10/02/2022). Do not touch the March file, it is our final test. `t_first` is in seconds since 1970, `session` groups the flows of the same port pair separated by less than one hour, `y` is 1 for a Miner.
  > Before giving the numbers, check two things: the dates go from 14/12/2021 to 10/02/2022, and the tuning set has 163,223 flows as in our report. If not, stop and find why (think of pandas 3 reading dates in microseconds).
  > If the share is close to 0 in every block, just say so: the leak would be negligible, and I do not want to claim one that does not exist.
- **Outcome kept:**
  - Checks passed: 2,024,903 flows from 14 Dec 2021 to 10 Feb 2022, 163,223 tuning flows and 32,825 validation flows, as in the report. March was not read.
  - Share of flows whose session is also in the training part, per block: 14.0%, 40.3%, 26.0%, 7.4%, 6.6% (Miner 4.1% to 33.4%, Other 7.1% to 44.5%). The leak is real: see AI_AUDIT, flaw 11.

---

## Other AI usage (one line each)

- Dataset search and comparison of candidate datasets (week 1): drafted with Claude, choices made by the team.
- LaTeX layout of the specification and of the step 2 report: drafted with Claude, content written and checked by the team.
- `src/cryptoaudit/*.py`, `experiments/01–04`, `tests/`, `audit/`: first versions drafted with Claude, then reviewed, run and corrected by the module owner.
- `experiments/05–08` and their journal notes (weeks 3 and 4): first versions drafted with Claude.
- Step 3 report and final report: largely drafted with Claude, from the results of our notebooks.
- Presentation: HTML deck made by A. Ben Yezza with the help of AI; slide 8 and part of the speaker notes updated with Claude in week 4.
- README: updated with Claude at the end of the project.
- Translation and proofreading of English text.
