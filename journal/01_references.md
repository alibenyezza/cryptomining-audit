# 01_references

## Question / hypothesis

How much of the task does the destination port alone solve, and what does a predictor that ignores the flow score (H1)?

## Motivation

- **Sourcing strategy:** user (project specification, objective O1)
- **Source(s):** specification Section 2: "ports alone reproduce most of the published scores" (H1); EDA: on Dec–Jan, 15 ports with more than 90% Miner share carry 98.0% of Miner flows.
- **Why this matters:** every later model must be read against these two floors. Without them, a high score could just be the port shortcut.

## Method

- **Files touched:** `src/cryptoaudit/pipeline.py` (`PortRule`, `dummy`), `src/cryptoaudit/evaluate.py`.
- **Change versus baseline:** first experiment.
  - Three predictors: majority prior (`DummyClassifier(strategy="prior")`), port lookup (smoothed Miner share of the port, learned on the training fold), and port rule (score 1 for ports with more than 90% Miner share and at least 50 flows).
  - The port statistics are fitted inside each fold, never on the whole table.
- **Cross-validation:** forward-chaining CV on Dec–Jan (`PurgedTimeSplit`: 5 folds, 24 h gap, validation flows of sessions seen in training removed); February as validation, purged the same way.
- **Out of scope for this experiment:** held-out ports (week 3, M3).

## Risks / things that could invalidate the result

- The labels were built from pool IP:port rules, so the port is partly circular: a high score here is expected and is not detection.
- 200k-flow sample of the deduplicated file; the per-flow bootstrap interval ignores host correlation.

## Status

- **State:** done
- **Approved by user on:** n/a (to be reviewed by the team)
- **Headline result:** port lookup PR-AUC 0.986 ± 0.010 (CV), 0.995 [0.988, 0.999] on February (session bootstrap); port rule 0.981 ± 0.015 and 0.979; dummy 0.398 ± 0.058. Rerun with the session-purged protocol (AI_AUDIT, flaw 8).
- **Implication for next iteration:** H1 holds on this data. The baseline and the AutoML search must use the behaviour view without any port.
