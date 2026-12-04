"""Design-file-only measurements (the March evaluation file is NOT read).
Temporal hold-out inside the design file: train = Dec 2021 + Jan 2022, validation = Feb 2022.
usage: python -I design_only.py <design.parquet>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

d = pd.read_parquet(sys.argv[1])
ts = pd.to_datetime(d["t_first"], unit="s")
d["sent_ratio"] = d.PACKETS / (d.PACKETS + d.PACKETS_REV)
d["bytes_ratio"] = d.BYTES / (d.BYTES + d.BYTES_REV + 1)
d["avg_pkt_len"] = (d.BYTES + d.BYTES_REV) / (d.PACKETS + d.PACKETS_REV)

tr = d[ts < "2022-02-01"].reset_index(drop=True)
va = d[ts >= "2022-02-01"].reset_index(drop=True)
print(f"design rows {len(d)}  miner share {d.y.mean():.4f} ({d.y.sum()} / {len(d)})")
print(f"train Dec-Jan rows {len(tr)} miner {tr.y.mean():.4f} | valid Feb rows {len(va)} miner {va.y.mean():.4f}")
print("monthly miner share:", d.groupby(ts.dt.to_period('M').astype(str)).y.mean().round(4).to_dict())

# ---- descriptive audit, design file only
print(f"\nrows repeating another row (content without timestamps and source port): {d.h_content.duplicated(keep=False).mean():.4f}")
print(f"Feb rows with a content twin in Dec-Jan (h_content): {va.h_content.isin(set(tr.h_content)).mean():.4f}")
print(f"Feb rows with a content twin in Dec-Jan (h_content_sp, source port included): {va.h_content_sp.isin(set(tr.h_content_sp)).mean():.4f}")
tr_miner_ports = set(tr.loc[tr.y == 1, "DST_PORT"])
vm = va[va.y == 1]
print(f"Feb miner flows whose DST_PORT was already a miner port in Dec-Jan: {vm.DST_PORT.isin(tr_miner_ports).mean():.4f}"
      f"  (distinct Feb miner ports {vm.DST_PORT.nunique()}, new ones {len(set(vm.DST_PORT) - tr_miner_ports)})")
oth, mi = d[d.y == 0], d[d.y == 1]
print(f"SRC_PORT < 1024: Other {(oth.SRC_PORT < 1024).mean():.4f}  Miner {(mi.SRC_PORT < 1024).mean():.4f}")
print(f"median duration (s): Miner {mi.duration.median():.1f}  Other {oth.duration.median():.2f}")

# ---- models: train Dec-Jan, validate Feb
N = 30
L = [f"len{j}" for j in range(N)]; D = [f"dir{j}" for j in range(N)]; F = [f"flg{j}" for j in range(N)]
I = [f"iat{j}" for j in range(N - 1)]
scal = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "PROTOCOL", "TCP_FLAGS", "TCP_FLAGS_REV", "duration",
        "sent_ratio", "bytes_ratio", "avg_pkt_len"]
sets = {
    "all features": scal + ["DST_PORT", "SRC_PORT", "ppi_n"] + L + D + F + I,
    "no ports": scal + ["ppi_n"] + L + D + F + I,
    "4 counters only": ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV"],
}
ytr, yva = tr.y.to_numpy(), va.y.to_numpy()


def show(name, p):
    print(f"{name:42s} F1 {f1_score(yva, p >= 0.5):.3f}  PR-AUC {average_precision_score(yva, p):.3f}"
          f"  ROC-AUC {roc_auc_score(yva, p):.3f}", flush=True)


print("\nvalidation = Feb 2022 (design file only)")
for name, cols in sets.items():
    m = HistGradientBoostingClassifier(early_stopping=False, random_state=0)
    m.fit(tr[cols].to_numpy(float), ytr)
    show(f"HGB, {name}", m.predict_proba(va[cols].to_numpy(float))[:, 1])

rng = np.random.RandomState(0)
idx = rng.choice(len(tr), size=min(500_000, len(tr)), replace=False)
cols = sets["no ports"]
lr = make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                   FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X))), StandardScaler(),
                   LogisticRegression(max_iter=2000, class_weight="balanced"))
lr.fit(tr[cols].to_numpy(float)[idx], ytr[idx])
show("LR baseline, no ports (500k sample)", lr.predict_proba(va[cols].to_numpy(float))[:, 1])

g = tr.groupby("DST_PORT").y.agg(["sum", "size"])
p_port = (g["sum"] + 1) / (g["size"] + 2)
s = va.DST_PORT.map(p_port).fillna(tr.y.mean()).to_numpy()
show("DST_PORT lookup P(miner|port)", s)
rule_ports = set(g[(g["size"] >= 50) & (g["sum"] / g["size"] > 0.9)].index)
rule = va.DST_PORT.isin(rule_ports).astype(float).to_numpy()
show(f"port rule ({len(rule_ports)} ports, >90% miner in Dec-Jan)", rule)
