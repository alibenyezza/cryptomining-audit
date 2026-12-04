"""M2/M4 - Evaluation protocol: time-ordered, session-purged splits and the project metrics.

Three blocks, in time order:
- tuning set: Dec 2021 - Jan 2022 (design file). Every choice (preprocessing, model, hyperparameters)
  is made with a forward-chaining CV inside this block;
- validation set: Feb 2022 (design file), starting one day after the tuning set, without the flows of sessions already
  seen in the tuning set. It confirms the choices and is never used to make them;
- test set: March 2022 (evaluation file), read once in week 4.
Positive class: Miner (label 1). Main metric: PR-AUC (average precision).
"""

import numpy as np
import pandas as pd
import skore
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, make_scorer, matthews_corrcoef, roc_curve
from sklearn.model_selection import TimeSeriesSplit

from . import PROJECT_ROOT, SEED

N_SPLITS = 5
GAP_HOURS = 24
TUNING_END = "2022-01-31"
VALIDATION_START = "2022-02-01"


def tuning_validation_split(df):
    """Dec-Jan rows for tuning, Feb rows for validation (the day in between is dropped). February flows whose
    session already appears in the tuning set are removed from validation."""
    ts = pd.to_datetime(df["t_first"], unit="s")
    tune = df[ts < TUNING_END].reset_index(drop=True)
    valid = df[ts >= VALIDATION_START]
    valid = valid[~valid["session"].isin(set(tune["session"]))].reset_index(drop=True)
    return tune, valid


class PurgedTimeSplit:
    """Forward-chaining CV on flows sorted by start time, with two guards.

    - Gap: training flows that start less than `gap_hours` before the validation block are dropped.
    - Purge: validation flows whose session (see data.add_sessions) appears in the training part are dropped,
      so the model is never validated on another piece of a connection it was trained on.
    """

    def __init__(self, t_first, sessions, n_splits=N_SPLITS, gap_hours=GAP_HOURS):
        self.t_first = np.asarray(t_first)
        self.sessions = np.asarray(sessions)
        self.n_splits = n_splits
        self.gap_hours = gap_hours

    def split(self, X=None, y=None, groups=None):
        assert np.all(np.diff(self.t_first) >= 0), "rows must be sorted by t_first"
        for train_idx, valid_idx in TimeSeriesSplit(self.n_splits).split(self.t_first):
            start = self.t_first[valid_idx[0]]
            train_idx = train_idx[self.t_first[train_idx] < start - self.gap_hours * 3600]
            seen = np.isin(self.sessions[valid_idx], self.sessions[train_idx])
            yield train_idx, valid_idx[~seen]

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def time_cv(df, n_splits=N_SPLITS, gap_hours=GAP_HOURS):
    return PurgedTimeSplit(df["t_first"], df["session"], n_splits, gap_hours)


def describe_folds(df, cv):
    """One row per fold: sizes, dates, Miner share and how many validation flows the purge removed."""
    ts = pd.to_datetime(df["t_first"], unit="s")
    rows = []
    blocks = TimeSeriesSplit(cv.n_splits).split(df)
    for k, ((tr, va), (_, block)) in enumerate(zip(cv.split(df), blocks)):
        rows.append({"fold": k, "train_rows": len(tr), "train_until": ts.iloc[tr[-1]].date(),
                     "valid_from": ts.iloc[block[0]].date(), "valid_until": ts.iloc[block[-1]].date(),
                     "valid_rows": len(va), "purged_share": round(1 - len(va) / len(block), 3),
                     "valid_miner_share": round(float(df["y"].iloc[va].mean()), 3)})
    return pd.DataFrame(rows)


def _positive_scores(y_score):
    y_score = np.asarray(y_score)
    return y_score[:, 1] if y_score.ndim == 2 else y_score


def recall_at_fpr(y_true, y_score, max_fpr=0.001):
    """Best recall reachable while flagging at most 0.1% of benign flows (about 23 false alerts a day here).

    The threshold is read on the scored data itself (a point of the ROC curve), so this is an upper bound of
    the recall an operator would get with a threshold frozen in advance (backlog B3).
    """
    fpr, tpr, _ = roc_curve(y_true, _positive_scores(y_score))
    return float(tpr[fpr <= max_fpr].max())


def pr_auc(y_true, y_score):
    return float(average_precision_score(y_true, _positive_scores(y_score)))


PR_AUC = make_scorer(pr_auc, response_method="predict_proba")
RECALL_AT_FPR = make_scorer(recall_at_fpr, response_method="predict_proba")
F1 = make_scorer(f1_score)
MCC = make_scorer(matthews_corrcoef)


def add_project_metrics(report):
    """Adds PR-AUC, recall at 0.1% FPR, F1 and MCC to a skore report, next to its default metrics."""
    for name, scorer in [("mcc", MCC), ("f1", F1), ("recall_at_fpr_0.1%", RECALL_AT_FPR), ("pr_auc", PR_AUC)]:
        report.metrics.add(scorer, name=name)
    return report


def bootstrap_ci(y_true, y_score, groups, metric=pr_auc, n_boot=500, seed=SEED):
    """95% interval of a metric by cluster bootstrap: whole sessions are resampled, not single flows, because
    the flows of one session are not independent."""
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), _positive_scores(y_score)
    codes, uniques = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    stats = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniques), len(uniques))
        i = np.concatenate([members[g] for g in picked])
        stats.append(metric(y_true[i], y_score[i]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def open_project():
    return skore.Project(name="cryptoaudit", mode="local", workspace=str(PROJECT_ROOT / "reports"))


def evaluate_models(models, X_tune, y_tune, X_valid, y_valid, cv, key, valid_sessions, n_jobs=None):
    """For each model: CV report on the tuning set and validation report (fit on tuning, score on February).

    Both skore reports are stored in the local project (`<key>-<name>-cv` and `<key>-<name>-feb`).
    Returns a table: CV mean +- std (the CV that chose the configuration, so slightly optimistic), and the
    February score with its session-bootstrap interval.
    """
    project = open_project()
    rows = {}
    with skore.configuration(show_progress=False):
        for name, model in models.items():
            cv_report = skore.CrossValidationReport(clone(model), X_tune, y_tune, splitter=cv, pos_label=1,
                                                    n_jobs=n_jobs)
            add_project_metrics(cv_report)
            project.put(f"{key}-{name}-cv", cv_report)
            feb_report = skore.EstimatorReport(clone(model), X_train=X_tune, y_train=y_tune, X_test=X_valid,
                                               y_test=y_valid, pos_label=1)
            add_project_metrics(feb_report)
            project.put(f"{key}-{name}-feb", feb_report)

            cv_frame = cv_report.metrics.summarize(data_source="test").frame()
            mean = cv_frame.filter(like="mean").iloc[:, 0]
            std = cv_frame.filter(like="std").iloc[:, 0]
            feb = feb_report.metrics.summarize(data_source="test").frame()
            score = feb_report.get_predictions(data_source="test", response_method="predict_proba")
            low, high = bootstrap_ci(y_valid, score, valid_sessions)
            rows[name] = {
                "CV PR-AUC": f"{mean['pr_auc']:.4f} ± {std['pr_auc']:.4f}",
                "CV recall@0.1%FPR": f"{mean['recall_at_fpr_0.1%']:.3f} ± {std['recall_at_fpr_0.1%']:.3f}",
                "Feb PR-AUC [95% CI]": f"{feb['pr_auc']:.4f} [{low:.4f}, {high:.4f}]",
                "Feb recall@0.1%FPR": round(float(feb["recall_at_fpr_0.1%"]), 3),
                "Feb F1": round(float(feb["f1"]), 3),
                "Feb MCC": round(float(feb["mcc"]), 3),
                "fit time (s)": round(float(mean["fit_time"]), 2),
            }
    return pd.DataFrame(rows).T
