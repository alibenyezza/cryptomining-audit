# Is cryptomining detection really solved? Shortcut audit on CESNET-MINER22

ESILV A4 Machine Learning project, group CCC1: Youssef Kharroubi, Théotime Archas, Ali Ben Yezza (major Cloud Computing & Cybersecurity).

We classify network flows as cryptomining (Miner) or not (Other) on the public benchmark CESNET-MINER22 and test whether the high published scores come from mining behaviour or from artefacts of the dataset (destination ports, a single benign subnet, duplicates). The week 1 specification is `report/Project_Specification_Week1.pdf`; the progress reports are `report/step2_report.pdf` and `report/step3_report.pdf`, and the final report is the `report/Report_Group_CCC1_*.pdf` file. The slides are in `presentation/web/`.

## Layout

| Path | Content |
|---|---|
| `src/cryptoaudit/data.py` | CSV → parquet (packet arrays expanded), deduplication, time-ordered sample |
| `src/cryptoaudit/features.py` | row-wise features: port view, behaviour view (no port), raw 30-packet sequences |
| `src/cryptoaudit/pipeline.py` | port references, logistic baseline, AutoML v0.1 Pipeline and search space |
| `src/cryptoaudit/evaluate.py` | tuning / validation / test protocol, time-ordered CV, metrics, skore reports |
| `data/eda.py`, `data/eda.md` | exploratory analysis of the design file and its written summary |
| `experiments/NN_name.py` | one script per experiment (`# %%` cells); executed copies in `notebooks/` |
| `journal/` | `JOURNAL.md` (index, decisions, results) and one design note per experiment |
| `audit/NN_name.py` | read-only review of the stored skore reports |
| `tests/` | leakage guards (`test_protocol.py`) and smoke tests of experiments 01 to 04 |
| `report/` | week 1 specification, step 2 and step 3 reports, final report (LaTeX + PDF) |
| `presentation/web/` | slides: `presentation.html` (open in a browser, arrows to navigate, F for full screen, N for the notes) and PDF export |
| `week1/` | week 1 exploration scripts and logs, kept for traceability |
| `ai_governance/` | `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md` |

## Protocol

| Block | Period | Use |
|---|---|---|
| Tuning | 14 Dec 2021 – 30 Jan 2022 | every choice: features, model, hyperparameters; 5-fold forward-chaining CV, 24 h gap, sessions purged |
| Validation | 1 – 10 Feb 2022 | confirms the choices, never used to make them; sessions seen in tuning removed |
| Test | March 2022 (evaluation file) | read once, in week 4 |

The design file is deduplicated before any split. Flows are grouped into sessions (same port pair, less than 1 h of silence) and a session never sits on both sides of a split. Destination and source ports are excluded from the behaviour view and only used by the shortcut references.

The March file is only read by `experiments/07_march_test.py`, with an alert threshold frozen before. A week 1 exploration script did read its labels (see `week1/README.md` and `ai_governance/AI_AUDIT.md`, flaw 1), so March is also reported on its flows without a twin in the design file.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
# put DeCryptoDatasets.tar.gz (https://zenodo.org/records/7189293, 350 MB) in data/raw/
python -m cryptoaudit.data        # builds data/processed/design.parquet (about 3 min)
python -m pytest                  # leakage guards and smoke tests
python -m ipykernel install --user --name cryptoaudit
jupytext --to ipynb experiments/01_references.py -o notebooks/01_references.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=cryptoaudit notebooks/01_references.ipynb
# same for 02_logreg_baseline, 03_automl_v01 (about 15 min), 04_ensembles_v02, 05_heldout_ports, 06_cnn1d,
# 07_march_test (builds data/processed/test.parquet on the first run), 08_ablations, and data/eda.py -> notebooks/01_eda.ipynb
```

Seed 42 everywhere (`cryptoaudit.SEED`). The searches run on a time-ordered random sample of 200,000 deduplicated flows (`load_dataset(n_rows=200_000)`). Reports are stored in a local skore project under `reports/`.
