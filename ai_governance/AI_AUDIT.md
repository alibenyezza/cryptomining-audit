# AI_AUDIT

Substantive flaws found in the outputs of generative AI tools, with the root cause and the verified fix (at least 4, at least one per member). Typos and LaTeX compile errors are not listed.

| # | Flaw (category) | Caught by | Week |
|---|---|---|---|
| 1 | Scores computed on the March test file (test-set leakage) | A. Ben Yezza | 1 |
| 2 | Validation scores computed before deduplication (duplicate leakage) | A. Ben Yezza | 1 |
| 3 | Wrong state-of-the-art figure, presented as verified (hallucinated reference value) | A. Ben Yezza | 1 |
| 4 | "No new pool in the test set": claim the data cannot support | A. Ben Yezza | 1 |
| 5 | "Soft voting needs SVC(probability=True)" for a bagged SVC (wrong API claim) | A. Ben Yezza | 2 (Lab 6) |
| 6 | Shuffled, stratified CV and a look at the March labels in the step 2 plan | A. Ben Yezza | 2 |
| 7 | Deduplication that used the labels of future folds | A. Ben Yezza | 2 |
| 8 | "A one-day gap keeps a connection on one side of the split": false (temporal leakage through sessions) | A. Ben Yezza (independent review) | 2 |
| 9 | Recall at 0.1% FPR presented as an operating recall (threshold read on the scored data) | A. Ben Yezza (independent review) | 2 |
| 10 | Class imbalance assumed instead of measured (unverified data assumption) | Y. Kharroubi | 1 |
| 11 | Stacking trained on folds that split sessions (leakage inside the ensemble) | T. Archas | 2 |
| 12 | Timestamps converted with the wrong unit under the pinned pandas version (wrong API assumption) | T. Archas | 2 |

---

## 1. Scores computed on the March test file

- **AI output:**
  - A prototype script trained on the design file (Dec–Feb) and scored on `decrypto_dataset_evaluation.csv` (March), which is the authors' test set.
  - It reported, for example, F1 0.999 for gradient boosting and 0.979 for a port lookup "that beats DeCrypto".
  - These numbers went into our first draft of the specification.
- **Root cause:** the prompt did not say which file was the test set, so the tool treated "the other file" as a free validation set.
- **Why it matters:** every later choice made after looking at March would be tuned on the test set. This is test-set reuse, the leakage that caps the grade.
- **Extent (full disclosure):** the week 1 script `week1/audit.py` also used the March labels for:
  - per-feature ROC-AUC;
  - port tables;
  - timing artefacts;
  - the twins between design and evaluation.
  So some week 1 observations (the port and source-port shortcuts) were first seen on March as well as on the design file. March is therefore not a fully blind test set, and the report will say so.
- **Fix (verified):**
  - The scores were recomputed with Dec–Jan as training and February as validation (`week1/design_only.py`), and March is no longer read.
  - The step 2 EDA recomputes every shortcut figure on Dec–Jan only.
  - In week 4, March is also scored on its flows without a twin in the design file (`deduplicate_against` in `data.py`).
  - In step 2, `src/cryptoaudit/data.py` only builds `evaluation.parquet` when called with `--evaluation`.
  - No experiment loads it, and `tests/test_protocol.py` checks that validation rows are all in February.
- **Before / after:**
  - Before: `fit(design) → score(evaluation)`.
  - After: `fit(Dec–Jan) → score(Feb)`; March is read once, in week 4.

## 2. Validation scores computed before deduplication

- **AI output:** the corrected February scores (flaw 1) were computed on raw rows: HGB F1 0.997, logistic regression 0.942, port lookup 0.952.
- **Root cause:** the tool reused the raw table, although it had itself measured that 30.4% of February rows have an identical twin in Dec–Jan (same content once timestamps and source port are ignored).
- **Why it matters:** a twin seen in training makes the validation score partly a memory test.
- **Fix (verified):**
  - Deduplicate before splitting, keeping the earliest copy (`deduplicate` in `data.py`), and drop February rows that have a twin in Dec–Jan.
  - Recomputed (`week1/design_dedup.py`): port lookup F1 0.995, logistic regression 0.967 with recall 0.54 at 0.1% FPR.
  - Test: `test_deduplication_leaves_one_copy_per_flow` and `test_tuning_and_validation_are_disjoint` (no shared content id, no shared session).

## 3. Wrong state-of-the-art figure, presented as verified

- **AI output:**
  - "DeCrypto F1 ≈ 0.917". The number was derived by subtracting the gain quoted in the Enhanced DeCrypto paper (96.08 − 4.37).
  - When we asked for a check, the tool confirmed it with the same subtraction.
- **Root cause:** the number was not read from a results table. The 4.37-point gain does not refer to the same F1 definition and setting.
- **Fix (verified):** we read the comparison table of NetTiSA (Koumar et al., Computer Networks 2024): DeCrypto accuracy 93.72, F1 90.59. The specification now cites 0.906, "as reported in [5]". Every published figure in the report is now taken from a table we opened ourselves.

## 4. "No new pool in the test set"

- **AI output:** "the temporal split never tests a new pool".
- **Root cause:** only destination ports had been compared. Pools are identified by IP address, and the dataset has no IP address.
- **Fix (verified):** the claim was replaced by what was measured: "99.97% of February Miner flows use a destination port already seen for miners in Dec–Jan". The specification states that pools cannot be identified.

## 5. "Soft voting needs SVC(probability=True)" for a bagged SVC (Lab 6)

- **AI output:** "Le vote soft a besoin de `SVC(probability=True)`. Sans cette option, il plante." ("Soft voting needs it; without this option, it crashes.") This was said for a `VotingClassifier(voting="soft")` over `BaggingClassifier(SVC())`.
- **Root cause:** the rule holds for a bare `SVC`. A `BaggingClassifier` provides `predict_proba` itself: without base probabilities, it uses the share of its estimators voting for each class.
- **Fix (verified):** the notebook ran soft voting over `BaggingClassifier(SVC())` without the option and did not fail. The option was left out, which also avoids the internal 5-fold Platt calibration cost.

## 6. Shuffled, stratified CV and a look at the March labels in the step 2 plan

- **AI output:** a step 2 plan written by an AI assistant said to use `StratifiedKFold(shuffle=True)` / `train_test_split(stratify=y)`, and to describe the Miner share "in each file", March included.
- **Root cause:** generic advice for imbalanced data applied to a time-ordered dataset, without the rule that the test file stays closed.
- **Why it matters:**
  - A shuffled CV trains on flows that come after the ones it validates.
  - Long mining connections are cut every 300 s into near-identical flows, so a shuffled split puts pieces of the same connection on both sides.
  - Reading March labels is test-set reuse (flaw 1 again).
- **Fix (verified):**
  - `time_cv` in `evaluate.py`: forward-chaining folds on rows sorted by start time, with a gap (later made session-aware, see flaw 8).
  - Test `test_time_folds_look_only_at_the_past_and_are_purged`.
  - The EDA reads only the design file (`data/eda.md`, first line).

## 7. Deduplication that used the labels of future folds

- **AI output:** a first version of `deduplicate` removed every duplicate group whose copies had different labels, by computing `groupby(content_id).y.nunique()` on the whole design file.
- **Root cause:** a cleaning rule that looks at labels across the whole table, February included. Rows of the tuning set could be removed because of a label seen in the validation period.
- **Fix (verified):**
  - The label is no longer used; the earliest copy of each group is kept: `drop_duplicates("content_id", keep="first")`.
  - The EDA then measured 0 groups with conflicting labels, so the result does not change. The rule is now leakage-free by construction.

## 8. "A one-day gap keeps a connection on one side of the split"

- **AI output:** the first `time_cv` (a `TimeSeriesSplit` with a gap of "about one day" counted in rows) claimed in its docstring that "a long connection cut by the exporter timeout cannot sit on both sides".
- **How it was caught:** an independent review of the code (a second AI session instructed to look for leakage, the result checked by us). We then measured it ourselves.
  - Mining connections are cut every 300 s and can last for days.
  - When flows of the same (source port, destination port) pair, separated by less than 1 h of silence, are chained into sessions, 49% of Miner flows belong to sessions longer than 24 h.
  - Between 0% and 21% of each validation fold belonged to a session already present in the training part.
- **Root cause:** a gap in rows (or in time) only separates flows, not connections that last longer than the gap.
- **Fix (verified):**
  - `add_sessions` in `data.py` builds the sessions on the raw rows, without the label.
  - `PurgedTimeSplit` in `evaluate.py` uses a time-based gap and drops from each validation fold the flows whose session appears in training. February is purged the same way.
  - Tests: `test_time_folds_look_only_at_the_past_and_are_purged` and `test_tuning_and_validation_are_disjoint`.
  - Confidence intervals now resample whole sessions (cluster bootstrap) instead of single flows.
- **Before / after (port lookup):**
  - Before: CV PR-AUC 0.987 ± 0.010, February interval [0.9937, 0.9954].
  - After: 0.986 ± 0.010, interval [0.9880, 0.9988].
  - The point scores barely move, but the per-flow interval was far too narrow.

## 9. Recall at 0.1% FPR presented as an operating recall

- **AI output:** the first journal entry read "recall 0.73 at 0.1% FPR on February" as what an analyst would get.
- **Root cause:** `recall_at_fpr` picks the threshold on the very data it scores (a point of the ROC curve). An operator must fix the threshold in advance.
- **Fix:**
  - The metric is now documented as an upper bound ("oracle ROC point").
  - The frozen-threshold version (threshold set on the last tuning fold, then applied to February and March) is the first item of the week 3 plan (backlog B3).

## 10. Class imbalance assumed instead of measured

- **AI output:** the week 1 specification drafted with Claude stated that "Miner flows are expected to be a small minority", justified PR-AUC by the rarity of positives, and planned "undersample the majority class if positives are extremely rare" as a fallback.
- **Root cause:** the text was written before the data was opened; the tool generalised from typical intrusion-detection datasets instead of measuring.
- **How it was caught:** running the first EDA on the design file (`value_counts` on LABEL): 695,496 Miner flows out of 2,024,903, i.e. 34.3%.
- **Fix (verified):** the specification now reports the measured share, justifies PR-AUC by its focus on the Miner class rather than by rarity, adds recall at a fixed FPR because it does not depend on the class ratio, notes that 34% is far above real-network prevalence, and the undersampling fallback was removed.
- **Before / after:** "Miner flows expected to be a small minority" → "34.3% Miner flows, moderately imbalanced; precision on this data overestimates precision on a real network".

## 11. Stacking trained on folds that split sessions

- **AI output:** in `experiments/04_ensembles_v02.py`, the stacking uses `KFold(5, shuffle=False)` to build the predictions its meta-model learns from, with the comment "contiguous blocks (KFold without shuffling) keep the time order inside the tuning set".
- **Root cause:**
  - The blocks are cut at a date, so a long mining session can sit on both sides of a cut (the same problem as flaw 8).
  - To predict one block, the base models are also trained on the blocks after it, so on the future.
- **Why it matters:** the meta-model learns its weights on predictions that are too good, so it can trust the models that memorise sessions too much. The published scores are not affected, because the outer CV and February are purged.
- **How it was caught:** found while reviewing the ensemble code, then measured on the 163,223 tuning flows.
  - Share of flows whose session also appears in the training part, per block: 14.0%, 40.3%, 26.0%, 7.4%, 6.6%.
  - This is as much as the 0 to 21% that made us fix the outer CV in flaw 8.
- **Fix (verified, step 3):** the stacking was removed from `experiments/04_ensembles_v02.py` and the soft voting kept. Voting only averages the probabilities, so it has no meta-model and no inner KFold. The notebook was run again: the bagging and soft voting scores did not change.
- **Before / after:**
  - Before: stacking CV PR-AUC 0.9997 ± 0.0004, February 0.9999, 199 s to fit, weights learned on folds that split sessions.
  - After: soft voting CV PR-AUC 0.9995 ± 0.0007, February 0.9999, recall at 0.1% FPR 0.998, 28 s to fit, no inner split.

## 12. Timestamps converted with the wrong unit

- **AI output:** in `src/cryptoaudit/data.py`, `parse_chunk` and `split_array` turn dates into seconds with `astype("int64") / 1e9`, which assumes that pandas stores them in nanoseconds.
- **Root cause:** with pandas 3.0.6, the version pinned in `requirements.txt`, these dates are stored in microseconds. The code relies on the old behaviour and nothing fails: the numbers are just wrong.
- **Why it matters:** anyone who follows the README gets every date in January 1970.
  - The tuning set has 200,000 flows instead of 163,223, and February is empty.
  - Sessions, the 24 h gap and the gaps between packets are wrong.
  - So the step 2 results could not be reproduced.
- **How it was caught:** I (T. Archas) rebuilt the data from the README to measure the stacking leak (flaw 11, PROMPT_LOG entry 4). The tuning set had 200,000 flows instead of the 163,223 of the report, and the dates started in 1970.
- **Fix (verified):**
  - `astype("datetime64[ns]")` is added before `astype("int64")` in both places.
  - After rebuilding `design.parquet`: dates from 14 Dec 2021 to 10 Feb 2022, 163,223 tuning flows and 32,825 validation flows, as in the report.
- **Before / after:**
  - Before: `first.astype("int64") / 1e9`, dates in 1970, 200,000 tuning flows.
  - After: `first.astype("datetime64[ns]").astype("int64") / 1e9`, dates from Dec 2021 to Feb 2022, 163,223 tuning flows.
