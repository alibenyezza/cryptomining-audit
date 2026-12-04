# %% [markdown]
# # EDA - CESNET-MINER22 design file (Dec 2021 - Feb 2022)
# The raw CSV is read-only; this script reads the parquet built by `python -m cryptoaudit.data`.
# The March evaluation file is NOT read here: it is the final test set, used once in week 4.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skrub
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from cryptoaudit import PROJECT_ROOT
from cryptoaudit.data import add_sessions, deduplicate, load_design, time_sample
from cryptoaudit.features import summary_features

EDA_DIR = PROJECT_ROOT / "data"
RAW = add_sessions(load_design())
RAW["month"] = pd.to_datetime(RAW["t_first"], unit="s").dt.strftime("%Y-%m")
RAW.shape

# %% [markdown]
# ## Table overview (skrub TableReport on a 100k-row sample of the per-flow columns)

# %%
SCALAR_COLS = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DST_PORT", "SRC_PORT", "PROTOCOL", "TCP_FLAGS",
               "TCP_FLAGS_REV", "duration", "ppi_n", "len0", "dir0", "iat0", "y"]
sample = time_sample(RAW, 100_000)
report = skrub.TableReport(sample[SCALAR_COLS], title="CESNET-MINER22 design (100k sample)", verbose=0)
report.write_html(EDA_DIR / "eda_design.html")
summary = json.loads(report.json())
pd.DataFrame([{"column": c["name"], "dtype": c["dtype"], "null_proportion": c["null_proportion"],
               "n_unique": c.get("n_unique")} for c in summary["columns"]])

# %% [markdown]
# ## Target: Miner share overall and per month

# %%
target = RAW.groupby("month").y.agg(flows="size", miners="sum", miner_share="mean").round(3)
target.loc["all"] = [len(RAW), int(RAW.y.sum()), round(RAW.y.mean(), 3)]
target

# %% [markdown]
# ## Missing values and constant columns

# %%
missing = {"scalar columns with NaN": int(RAW[SCALAR_COLS].isna().any().sum()),
           "flows with fewer than 30 packets recorded": round(float((RAW.ppi_n < 30).mean()), 3),
           "PROTOCOL values": RAW.PROTOCOL.unique().tolist()}
ppi_by_class = RAW.groupby("y").ppi_n.describe().round(1)
missing, ppi_by_class

# %% [markdown]
# ## Structure: time order and duplicates

# %%
dedup = deduplicate(RAW)
groups = RAW.groupby("content_id").y.nunique()
feb = RAW[RAW.month == "2022-02"]
before_feb = set(RAW.loc[RAW.month < "2022-02", "content_id"])
duplicates = {
    "rows": len(RAW),
    "rows after content deduplication": len(dedup),
    "share of rows repeating an earlier flow": round(1 - len(dedup) / len(RAW), 3),
    "content groups with conflicting labels": int((groups > 1).sum()),
    "Feb rows with a twin in Dec-Jan": round(float(feb.content_id.isin(before_feb).mean()), 3),
    "Miner share after deduplication": round(float(dedup.y.mean()), 3),
    "majority-class accuracy after deduplication": round(float(1 - dedup.y.mean()), 3),
    "start": str(pd.to_datetime(RAW.t_first.min(), unit="s")),
    "end": str(pd.to_datetime(RAW.t_first.max(), unit="s")),
    "captured days": int(pd.to_datetime(RAW.t_first, unit="s").dt.date.nunique()),
}
duplicates

# %% [markdown]
# ## Sessions: long connections cut into 300 s flows
# A session chains flows of the same (source port, destination port) pair separated by less than one hour of
# silence (see `add_sessions`). Flows of one session must stay on one side of every split.

# %%
sessions = dedup.groupby("session").agg(flows=("y", "size"), start=("t_first", "min"), end=("t_first", "max"),
                                        miner=("y", "max"))
sessions["hours"] = (sessions.end - sessions.start) / 3600
{"sessions": len(sessions),
 "flows per session, Miner": round(float(sessions[sessions.miner == 1].flows.mean()), 1),
 "flows per session, Other": round(float(sessions[sessions.miner == 0].flows.mean()), 2),
 "Miner flows in sessions longer than 24 h": round(float(sessions[(sessions.miner == 1) & (sessions.hours > 24)].flows.sum()
                                                         / sessions[sessions.miner == 1].flows.sum()), 3)}

# %% [markdown]
# ## Associations with the target: single-feature ROC-AUC (shortcut detector)
# Computed on the tuning period (Dec-Jan) only, so that no decision uses February labels.
# A value near 1 for one raw column means that column alone separates the classes: a possible leakage or
# artefact of how the labels were built.

# %%
tune = dedup[dedup.month < "2022-02"]

# %%
def single_auc(x, y):
    a = roc_auc_score(y, x)
    return round(max(a, 1 - a), 3)


cols = ["DST_PORT", "SRC_PORT", "duration", "BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "TCP_FLAGS",
        "TCP_FLAGS_REV", "ppi_n"]
auc = pd.Series({c: single_auc(tune[c].to_numpy(float), tune.y) for c in cols}).sort_values(ascending=False)
auc

# %%
ports = tune.groupby("DST_PORT").y.agg(flows="size", miners="sum")
ports["miner_share"] = ports.miners / ports.flows
miner_ports = ports[(ports.flows >= 50) & (ports.miner_share > 0.9)]
top5 = ports.sort_values("miners", ascending=False).head(5)
port_facts = {
    "top 5 ports by Miner flows": top5.index.tolist(),
    "share of Miner flows on these 5 ports": round(top5.miners.sum() / tune.y.sum(), 3),
    "ports with >90% Miner share (>=50 flows)": len(miner_ports),
    "Miner flows on those ports": round(miner_ports.miners.sum() / tune.y.sum(), 3),
    "Other flows on those ports": round((miner_ports.flows - miner_ports.miners).sum() / (tune.y == 0).sum(), 4),
    "SRC_PORT < 1024, Other": round(float((tune.loc[tune.y == 0, "SRC_PORT"] < 1024).mean()), 3),
    "SRC_PORT < 1024, Miner": round(float((tune.loc[tune.y == 1, "SRC_PORT"] < 1024).mean()), 3),
    "median duration (s), Miner": round(float(tune.loc[tune.y == 1, "duration"].median()), 1),
    "median duration (s), Other": round(float(tune.loc[tune.y == 0, "duration"].median()), 1),
    "duration 295-330 s, Miner": round(float(tune.loc[tune.y == 1, "duration"].between(295, 330).mean()), 3),
    "duration 295-330 s, Other": round(float(tune.loc[tune.y == 0, "duration"].between(295, 330).mean()), 3),
    "Feb Miner flows on a port already used by miners in Dec-Jan (labels of Feb read only here, after the choices)":
        round(float(dedup.loc[(dedup.month == "2022-02") & (dedup.y == 1), "DST_PORT"].isin(
            set(tune.loc[tune.y == 1, "DST_PORT"])).mean()), 4),
}
port_facts

# %%
assoc = skrub.column_associations(time_sample(tune, 50_000)[SCALAR_COLS])
assoc[(assoc.left_column_name == "y") | (assoc.right_column_name == "y")].head(15)

# %% [markdown]
# ## Distributions (log scale) per class

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for ax, col in zip(axes, ["BYTES", "BYTES_REV", "PACKETS", "duration"]):
    for label, name in [(0, "Other"), (1, "Miner")]:
        ax.hist(np.log10(1 + tune.loc[tune.y == label, col]), bins=60, alpha=0.5, density=True, label=name)
    ax.set_title(f"log10(1 + {col})")
axes[0].legend()
plt.tight_layout()
plt.savefig(EDA_DIR / "eda_distributions.png", dpi=120)
plt.show()

# %% [markdown]
# ## Correlations and dimension reduction on the behaviour features

# %%
behaviour = summary_features(time_sample(tune, 100_000)).fillna(0)
corr = behaviour.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().sort_values(ascending=False)
pca = PCA().fit(StandardScaler().fit_transform(behaviour))
{"behaviour features": behaviour.shape[1],
 "pairs with |r| > 0.9": int((upper > 0.9).sum()),
 "top pairs": upper.head(8).round(3).to_dict(),
 "components for 90% variance": int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1),
 "components for 99% variance": int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.99) + 1)}
