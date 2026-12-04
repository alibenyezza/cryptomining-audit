# Week 1 exploration scripts (kept for traceability)

These scripts produced the figures of the week 1 specification. They are superseded by `src/cryptoaudit/`.

| Script | What it does | Reads March? |
|---|---|---|
| `parse.py` | CSV to parquet (first version of `cryptoaudit.data`) | builds both files |
| `audit.py` | shortcut audit: per-feature AUC, port tables, duplicates, design/evaluation twins | **yes, with labels** |
| `design_only.py` / `.log` | Dec–Jan → Feb holdout, no deduplication | no |
| `design_dedup.py` / `.log` | same after deduplication, duration/flag ablations, Other flows per day | no |

`audit.py` read the labels of the March evaluation file during week 1 (see `ai_governance/AI_AUDIT.md`, flaw 1). March is therefore not a fully blind test set: in week 4 we will report it as such, and also on the March flows that have no twin in the design file.
