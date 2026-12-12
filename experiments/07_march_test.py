# %% [markdown]
# # 07_march_test - single test on March 2022 (week 4)
# The models of 01-04 are trained on Dec-Jan exactly as for February, then scored once on the March evaluation
# file. March is also scored without the flows that have a twin in the design file (AI_AUDIT, flaw 1).
# The alert threshold for 0.1% FPR is frozen on the last tuning fold, before March is read.
# It also measures the train/March shift and compares the soft voting with the baseline by a paired bootstrap.
# Design note: `journal/07_march_test.md`.

# %%
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier

from cryptoaudit import SEED
from cryptoaudit.data import (PROCESSED, RAW, add_sessions, build_parquet, deduplicate, deduplicate_against,
                              load_dataset, load_design)
from cryptoaudit.evaluate import bootstrap_ci, pr_auc, recall_at_fpr, time_cv, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import PortRule, logistic_baseline, tuned_models

df, _ = load_dataset()
tune, _ = tuning_validation_split(df)
y_tune = tune["y"].to_numpy()

test_path = PROCESSED / "test.parquet"
if not test_path.exists():
    build_parquet(RAW / "DeCryptoDatasets" / "decrypto_dataset_evaluation.csv", test_path)
march = deduplicate(add_sessions(pd.read_parquet(test_path).sort_values("t_first", kind="stable")))
march_new = deduplicate_against(march, load_design())
print(len(march), "March flows,", len(march_new), "without a twin in the design file")
print("Miner share:", round(march["y"].mean(), 3), round(march_new["y"].mean(), 3))

# %% [markdown]
# ## Models (same configurations as in 01, 02 and 04)

# %%
summary_cols = list(make_views(tune.head(5))["behaviour"].columns)
seq_cols = list(make_views(tune.head(5))["behaviour_seq"].columns)
base = tuned_models(summary_cols, seq_cols)
models = {
    "port lookup (reference)": ("port", PortRule(as_rule=False)),
    "baseline (logistic regression)": ("behaviour", logistic_baseline(C=0.01)),
    "gradient boosting": ("behaviour_seq", base["hgb"]),
    "random forest": ("behaviour_seq", base["forest"]),
    "soft voting": ("behaviour_seq", VotingClassifier(
        [("logreg", base["logreg"]), ("forest", base["forest"]), ("hgb", base["hgb"])], voting="soft")),
}

# %% [markdown]
# ## Frozen threshold: 0.1% of the benign flows of the last tuning fold are above it

# %%
train_idx, last_idx = list(time_cv(tune).split())[-1]
views_tune = make_views(tune)
thresholds = {}
for name, (view, model) in models.items():
    X = views_tune[view]
    s = clone(model).fit(X.iloc[train_idx], y_tune[train_idx]).predict_proba(X.iloc[last_idx])[:, 1]
    thresholds[name] = np.quantile(s[y_tune[last_idx] == 0], 0.999)
thresholds

# %% [markdown]
# ## March results
# PR-AUC with its 95% session-bootstrap interval, oracle recall at 0.1% FPR (as for February), and recall and false
# positive rate with the frozen threshold (what an operator would really get).

# %%
def scores_on(data, fitted):
    views = make_views(data)
    return {name: fitted[name].predict_proba(views[view])[:, 1] for name, (view, _) in models.items()}


def results(data, scores):
    y = data["y"].to_numpy()
    rows = {}
    for name, s in scores.items():
        low, high = bootstrap_ci(y, s, data["session"])
        alert = s > thresholds[name]
        rows[name] = {"PR-AUC [95% CI]": f"{pr_auc(y, s):.4f} [{low:.4f}, {high:.4f}]",
                      "recall@0.1%FPR (oracle)": round(recall_at_fpr(y, s), 3),
                      "recall, frozen threshold": round(alert[y == 1].mean(), 3),
                      "FPR, frozen threshold": f"{alert[y == 0].mean():.4%}"}
    return pd.DataFrame(rows).T


fitted = {name: clone(model).fit(views_tune[view], y_tune) for name, (view, model) in models.items()}
march_scores = scores_on(march, fitted)
results(march, march_scores)

# %%
results(march_new, scores_on(march_new, fitted))

# %% [markdown]
# ## Train/March shift per feature (no March label used)
# Effect size of each behaviour feature: difference of means divided by the pooled standard deviation (Cohen's d).
# |d| < 0.2 is usually read as negligible, 0.5 as medium, 0.8 as large.

# %%
f_tune, f_march = views_tune["behaviour"], make_views(march)["behaviour"]
pooled = ((f_tune.var() + f_march.var()) / 2) ** 0.5
shift = ((f_march.mean() - f_tune.mean()) / pooled).dropna()
print((shift.abs() >= 0.2).sum(), "features out of", len(shift), "with |d| >= 0.2")
shift.reindex(shift.abs().sort_values(ascending=False).index).head(10).round(2)

# %% [markdown]
# ## Paired session bootstrap: soft voting vs baseline on March
# The same resampled sessions are used for both models; p-value = share of resamples where the voting is not better.

# %%
y = march["y"].to_numpy()
s_vote, s_base = march_scores["soft voting"], march_scores["baseline (logistic regression)"]
codes = pd.factorize(march["session"])[0]
members = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_list()
rng = np.random.default_rng(SEED)
diffs = []
for _ in range(500):
    i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
    diffs.append(pr_auc(y[i], s_vote[i]) - pr_auc(y[i], s_base[i]))
diffs = np.array(diffs)
print(f"PR-AUC difference {pr_auc(y, s_vote) - pr_auc(y, s_base):.4f} "
      f"[{np.percentile(diffs, 2.5):.4f}, {np.percentile(diffs, 97.5):.4f}], p = {np.mean(diffs <= 0):.3f}")
