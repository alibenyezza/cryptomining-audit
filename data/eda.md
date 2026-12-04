# EDA: CESNET-MINER22, design file

_Generated from `data/eda.py` (executed copy: `notebooks/01_eda.ipynb`) on 2026-12-03. The March evaluation file was not read._

## Dataset at a glance

- **Tables:** one, `decrypto_dataset_design.csv` (parsed to `data/processed/design.parquet` by `python -m cryptoaudit.data`)
- **Shape:** 2,024,903 flows × 16 raw columns. After parsing, the packet arrays become 30 columns each (sizes, directions, flags) plus 29 gaps between packets.
- **Period:** 14 Dec 2021 to 10 Feb 2022, 59 captured days.
- **Target:** `LABEL`, binary, recoded as `y = 1` for Miner and `y = 0` for Other.
- **Rich report:** [eda_design.html](eda_design.html), a skrub TableReport on a 100k-row sample.

## Per-column findings

- No missing value in the scalar columns.
- The packet arrays are shorter than 30 for 60.5% of the flows: the flow simply has fewer packets. This missingness is structural, not an error.
  - We keep `ppi_n`, the number of recorded packets, as a feature.
  - The missing positions stay NaN for the tree models. The linear models get them filled with 0 plus an indicator.
- `PROTOCOL` is constant (always 6, TCP): dropped.
- In `TCP_FLAGS`, ACK is always set and URG never is: these two bits are dropped.
- `TIME_FIRST` and `TIME_LAST` are absolute dates. Only their difference (the duration) and the gaps between packets are kept. The raw dates would let a model learn the capture calendar.
- `SRC_PORT` is chosen by the client's operating system. It carries no mining behaviour but reveals the benign subnet (see Associations): excluded from every view.
- **Duplicates:** 41.3% of the rows repeat an earlier flow once timestamps and source port are ignored (1,189,505 unique flows remain).
  - No duplicate group has conflicting labels.
  - 30.4% of the February rows have a twin in December–January, so without deduplication a time split would validate on flows already seen in training.

## Target

| Month | Flows | Miner | Miner share |
|---|---|---|---|
| Dec 2021 | 541,339 | 196,922 | 0.364 |
| Jan 2022 | 1,177,222 | 383,905 | 0.326 |
| Feb 2022 | 306,342 | 114,669 | 0.374 |
| All | 2,024,903 | 695,496 | 0.343 |

- After deduplication the Miner share is 0.409.
- The imbalance is moderate, but always predicting Other already gives 65.7% accuracy on the raw rows (59.1% after deduplication), so accuracy is not used. The main metric is PR-AUC, plus recall at 0.1% false positives.
- The real Miner share in a network is far lower, so precision measured here is optimistic.

## Structure

- The flows are ordered in time and the authors' split is temporal (design file, then March). Evaluation therefore uses a forward-chaining CV ordered by start time, not a shuffled K-fold. Long connections are cut every 300 s and 49% of Miner flows belong to sessions longer than 24 h, so the CV (`PurgedTimeSplit`) also drops from each validation fold the flows whose session appears in training, after a 24 h gap.
- There is no host or IP column, so flows cannot be grouped by machine. Confidence intervals computed per flow are optimistic.

## Associations

Single-column ROC-AUC on the deduplicated tuning period (Dec–Jan only, so that no choice uses February labels), with the raw value used as the score (1 = perfect separation):

| Column | AUC | Column | AUC |
|---|---|---|---|
| SRC_PORT | 0.899 | ppi_n | 0.695 |
| BYTES_REV | 0.787 | TCP_FLAGS | 0.683 |
| PACKETS_REV | 0.781 | duration | 0.674 |
| PACKETS | 0.767 | DST_PORT (as a number) | 0.585 |
| TCP_FLAGS_REV | 0.700 | BYTES | 0.540 |

**Possible leakage, flagged:**
- **`DST_PORT` used as a category.**
  - 15 ports with more than 90% Miner flows (at least 50 flows) carry 98.0% of the Miner flows and less than 0.005% of the Other flows.
  - The five main ports (4444, 5555, 14444, 3333, 443) carry 96.8% of the Miner flows.
  - 99.97% of the February Miner flows use a destination port already used by miners in Dec–Jan (February labels read only for this check, after the choices).
  - The labels were built from pool IP:port rules, so this feature is partly circular.
- **`SRC_PORT`.** 27.9% of Other flows use a source port below 1024, against 0% of Miner flows. This is a trace of the single benign subnet, not of mining.
- **`duration`.** The median duration is 300.1 s for Miner flows (the exporter's active timeout cuts long connections) against 45.1 s for Other flows. 83.7% of Miner flows last 295 to 330 s, against 39.2% of Other flows.

These figures are on the deduplicated Dec–Jan table. The week-1 specification gave the same facts on the raw rows (five ports carried 92%, and so on).

Feature-to-feature: in the 31 behaviour features, 5 pairs have |r| > 0.9 (for example packets in both directions, 0.975). PCA needs 12 components for 90% of the variance and 22 for 99%: the features are partly redundant but not low-rank.

## Modelling implications

- Deduplicate before splitting, and keep the earliest copy of each flow.
- Time-ordered CV with a gap; the March file stays untouched until the final test.
- Two views:
  - **Port view:** destination port only. It measures the shortcut.
  - **Behaviour view:** counters, duration, flag bits and statistics of the first 30 packets, with no port at all.
- Ports are only used by the reference predictors.
- Log transform for the heavy-tailed counters; scaling fitted inside the Pipeline (linear models only).
- Correlated features: L2 regularisation for the logistic baseline. Automatic selection (SelectKBest) is a dimension of the AutoML search, rather than a fixed PCA that would hide which flow characteristics drive the predictions.
- Metrics: PR-AUC (main), recall at 0.1% FPR, F1 (to compare with published work), MCC.

## Open questions

- How many of the Miner flows on port 443 are TLS-wrapped pool connections? We cannot check it without server names.
- Does the behaviour view still encode the benign subnet (duration, flags, sizes)? This is hypothesis H2, tested by ablation in week 3.
