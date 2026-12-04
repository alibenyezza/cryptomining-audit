"""Design-file-only measurements AFTER deduplication, with feature ablations (March file NOT read).
Train = Dec 2021 + Jan 2022 (deduplicated); validation = Feb 2022 (deduplicated, rows with a twin in train removed).
Duplicates = same content once timestamps and source port are ignored (column h_content).
usage: python -I design_dedup.py <design.parquet>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_curve

d = pd.read_parquet(sys.argv[1])
ts = pd.to_datetime(d["t_first"], unit="s")
d["sent_ratio"] = d.PACKETS / (d.PACKETS + d.PACKETS_REV)
d["bytes_ratio"] = d.BYTES / (d.BYTES + d.BYTES_REV + 1)
d["avg_pkt_len"] = (d.BYTES + d.BYTES_REV) / (d.PACKETS + d.PACKETS_REV)

tr = d[ts < "2022-02-01"].drop_duplicates("h_content").reset_index(drop=True)
va = d[ts >= "2022-02-01"].drop_duplicates("h_content")
va = va[~va.h_content.isin(set(tr.h_content))].reset_index(drop=True)
print(f"after dedup: train {len(tr)} rows (miner {tr.y.mean():.3f}) | Feb validation {len(va)} rows (miner {va.y.mean():.3f})")

N = 30
L = [f"len{j}" for j in range(N)]; D = [f"dir{j}" for j in range(N)]; F = [f"flg{j}" for j in range(N)]
I = [f"iat{j}" for j in range(N - 1)]
counters = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "sent_ratio", "bytes_ratio", "avg_pkt_len"]
flags = ["TCP_FLAGS", "TCP_FLAGS_REV"]
behaviour = counters + flags + ["duration", "ppi_n"] + L + D + F + I
sets = {
    "all features (with ports)": behaviour + ["DST_PORT", "SRC_PORT"],
    "behaviour view (no ports)": behaviour,
    "no ports, no duration": [c for c in behaviour if c != "duration"],
    "no ports, no flags/directions": [c for c in behaviour if c not in flags + D + F],
    "no ports, no duration/flags/directions": [c for c in behaviour if c not in flags + D + F + ["duration"]],
}
ytr, yva = tr.y.to_numpy(), va.y.to_numpy()


def show(name, p):
    fpr, tpr, _ = roc_curve(yva, p)
    rec = tpr[fpr <= 0.001].max() if (fpr <= 0.001).any() else 0.0
    print(f"{name:46s} F1 {f1_score(yva, p >= 0.5):.3f}  PR-AUC {average_precision_score(yva, p):.3f}"
          f"  recall@FPR0.1% {rec:.3f}", flush=True)


print("\nvalidation = Feb 2022, deduplicated, no twin in Dec-Jan")
g = tr.groupby("DST_PORT").y.agg(["sum", "size"])
show("DST_PORT alone (P(miner|port) lookup)", va.DST_PORT.map((g["sum"] + 1) / (g["size"] + 2)).fillna(tr.y.mean()).to_numpy())
rule_ports = set(g[(g["size"] >= 50) & (g["sum"] / g["size"] > 0.9)].index)
show(f"port rule ({len(rule_ports)} ports >90% miner)", va.DST_PORT.isin(rule_ports).astype(float).to_numpy())

for name, cols in sets.items():
    m = HistGradientBoostingClassifier(early_stopping=False, random_state=0)
    m.fit(tr[cols].to_numpy(float), ytr)
    show(f"HGB, {name}", m.predict_proba(va[cols].to_numpy(float))[:, 1])

rng = np.random.RandomState(0)
idx = rng.choice(len(tr), size=min(500_000, len(tr)), replace=False)
cols = sets["behaviour view (no ports)"]
lr = make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                   FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X))), StandardScaler(),
                   LogisticRegression(max_iter=2000, class_weight="balanced"))
lr.fit(tr[cols].to_numpy(float)[idx], ytr[idx])
show("LR baseline, behaviour view (500k sample)", lr.predict_proba(va[cols].to_numpy(float))[:, 1])

days = (pd.Timestamp("2022-02-11") - pd.Timestamp("2021-12-14")).days
n_days = ts.dt.date.nunique()
print(f"\nOther flows per captured day (training file): {int((d.y == 0).sum() / n_days)} over {n_days} days")
