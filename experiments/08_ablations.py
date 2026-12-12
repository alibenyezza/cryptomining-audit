# %% [markdown]
# # 08_ablations - which behaviour features carry the known pools? (H2, objective O1)
# The tuned random forest of 03 is trained on Dec-Jan with one feature group removed, then with one group only, and
# scored on February. No port in any model. Design note: `journal/08_ablations.md`.

# %%
import pandas as pd

from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import bootstrap_ci, pr_auc, recall_at_fpr, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import tuned_models

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
X_tune, X_valid = make_views(tune)["behaviour"], make_views(valid)["behaviour"]
y_tune, y_valid = tune["y"].to_numpy(), valid["y"].to_numpy()

GROUPS = {
    "duration": ["log_duration"],
    "flags": [c for c in X_tune.columns if c.startswith("flag_")] + ["psh_share"],
    "directions": ["first_dir", "client_share", "dir_changes"],
    "sizes": ["log_bytes", "log_bytes_rev", "log_packets", "log_packets_rev", "bytes_ratio", "packets_ratio",
              "log_avg_len_fwd", "log_avg_len_rev", "ppi_n", "len_fwd_mean", "len_fwd_max", "len_rev_mean",
              "len_rev_max", "len_std"],
    "timing": ["log_iat_mean", "log_iat_median", "log_iat_max", "log_iat_std"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(X_tune.columns)

# %% [markdown]
# ## February scores without each group, and with each group alone
# Same metrics as 01-06: PR-AUC with its 95% session-bootstrap interval and recall at 0.1% FPR (oracle threshold).

# %%
def score(cols):
    forest = tuned_models(cols, cols)["forest"]
    s = forest.fit(X_tune[cols], y_tune).predict_proba(X_valid[cols])[:, 1]
    low, high = bootstrap_ci(y_valid, s, valid["session"])
    return {"features": len(cols), "Feb PR-AUC [95% CI]": f"{pr_auc(y_valid, s):.4f} [{low:.4f}, {high:.4f}]",
            "Feb recall@0.1%FPR": round(recall_at_fpr(y_valid, s), 3)}


rows = {"all 31 features": score(list(X_tune.columns))}
for name, cols in GROUPS.items():
    rows[f"without {name}"] = score([c for c in X_tune.columns if c not in cols])
for name, cols in GROUPS.items():
    rows[f"{name} only"] = score(cols)
pd.DataFrame(rows).T
