# %% [markdown]
# # 05_heldout_ports - does the port-free forest still detect miners on a port it never saw? (H3, objective O3)
# For each of the 5 main mining ports, the Miner flows of that port are removed from the tuning set, the random
# forest is trained, and its recall on the February miners of that port is compared with the standard training.
# Design note: `journal/05_heldout_ports.md`.

# %%
import pandas as pd
from sklearn.base import clone

from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import bootstrap_ci, recall_at_fpr, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import tuned_models

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
X_tune, X_valid = make_views(tune)["behaviour_seq"], make_views(valid)["behaviour_seq"]
summary_cols = list(make_views(tune.head(5))["behaviour"].columns)
forest = tuned_models(summary_cols, list(X_tune.columns))["forest"]
PORTS = [4444, 5555, 14444, 3333, 443]

# %% [markdown]
# ## Recall at 0.1% FPR on the February miners of each port
# Scored on all February Other flows plus the February Miner flows of the port. The threshold is read on these
# scores (oracle, as in 01-04), and the 95% interval resamples whole sessions.

# %%
def port_recall(score, port):
    rows = (valid["y"] == 0) | (valid["DST_PORT"] == port)
    y, s, groups = valid["y"][rows], score[rows.to_numpy()], valid["session"][rows]
    low, high = bootstrap_ci(y, s, groups, metric=recall_at_fpr)
    return f"{recall_at_fpr(y, s):.3f} [{low:.3f}, {high:.3f}]"


standard = clone(forest).fit(X_tune, tune["y"]).predict_proba(X_valid)[:, 1]
rows = {}
for port in PORTS:
    keep = ~((tune["DST_PORT"] == port) & (tune["y"] == 1))
    heldout = clone(forest).fit(X_tune[keep], tune["y"][keep]).predict_proba(X_valid)[:, 1]
    miners = (valid["DST_PORT"] == port) & (valid["y"] == 1)
    rows[port] = {"Feb miner flows": int(miners.sum()), "Feb sessions": valid["session"][miners].nunique(),
                  "recall, standard training": port_recall(standard, port),
                  "recall, port held out": port_recall(heldout, port)}
pd.DataFrame(rows).T

# %% [markdown]
# ## Why 3333 collapses: medians of a few features on the tuning set
# Diagnosis only, on the tuning set (no choice is made from it).

# %%
f = make_views(tune)["behaviour"]
group = pd.Series("other miners", index=tune.index)
group[(tune["DST_PORT"] == 3333) & (tune["y"] == 1)] = "3333 miners"
group[tune["y"] == 0] = "Other (benign)"
cols = ["log_duration", "log_packets", "log_packets_rev", "log_bytes", "log_bytes_rev", "ppi_n", "client_share",
        "log_iat_median"]
f[cols].groupby(group).median().T.round(2)
