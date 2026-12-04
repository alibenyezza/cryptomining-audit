"""Shortcut / leakage audit. usage: python -I audit.py <design.parquet> <eval.parquet>"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score

des = pd.read_parquet(sys.argv[1]); ev = pd.read_parquet(sys.argv[2])
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
for name, d in [("design", des), ("eval", ev)]:
    d["month"] = pd.to_datetime(d["t_first"], unit="s").dt.to_period("M").astype(str)
    d["hour"] = pd.to_datetime(d["t_first"], unit="s").dt.hour
    d["date"] = pd.to_datetime(d["t_first"], unit="s").dt.date
    print(f"\n=== {name}: {len(d)} rows, miner share {d.y.mean():.4f}")
    print(d.groupby("month").y.agg(["size", "sum", "mean"]))
    print("date range per class:", d.groupby("y").date.agg(["min", "max", "nunique"]).to_dict("index"))
    print("PROTOCOL counts:", d.PROTOCOL.value_counts().to_dict())
    print("ppi_n dist per class (quantiles):"); print(d.groupby("y").ppi_n.describe())

def auc1(x, y):
    m = np.isfinite(x)
    if m.sum() < 100 or len(np.unique(y[m])) < 2: return np.nan
    a = roc_auc_score(y[m], x[m]); return max(a, 1 - a)

feats = ["BYTES","BYTES_REV","PACKETS","PACKETS_REV","DST_PORT","SRC_PORT","PROTOCOL","TCP_FLAGS","TCP_FLAGS_REV",
         "duration","ppi_n","len0","len1","len2","len3","dir0","dir1","dir2","flg0","flg1","iat0","iat1","iat2",
         "t_first","hour","ppi_t0_offset_ms","ppi_t0_us","tf_us"]
rows = []
for f in feats:
    rows.append((f, auc1(des[f].to_numpy(float), des.y.to_numpy()), auc1(ev[f].to_numpy(float), ev.y.to_numpy())))
print("\n=== single-feature ROC-AUC (max(auc,1-auc), raw value as score)")
print(pd.DataFrame(rows, columns=["feature", "AUC_design", "AUC_eval"]).sort_values("AUC_eval", ascending=False).to_string(index=False))

# categorical port lookup learned on design -> eval
print("\n=== port lookup tables (P(miner|port) fitted on design, applied to eval; unseen ports -> design prior)")
for col in ["DST_PORT", "SRC_PORT"]:
    g = des.groupby(col).y.agg(["sum", "size"])
    p = (g["sum"] + 1) / (g["size"] + 2)
    s = ev[col].map(p).fillna(des.y.mean()).to_numpy()
    print(col, "eval ROC-AUC %.4f PR-AUC %.4f F1@0.5 %.4f  eval rows with port unseen in design: %.4f" % (
        roc_auc_score(ev.y, s), average_precision_score(ev.y, s), f1_score(ev.y, s > 0.5), ev[col].map(p).isna().mean()))

for name, d in [("design", des), ("eval", ev)]:
    print(f"\n=== {name}: top DST_PORT for Miner"); vc = d[d.y == 1].DST_PORT.value_counts(); print((vc / vc.sum()).head(15).round(4).to_dict())
    print(f"{name}: top DST_PORT for Other"); vc = d[d.y == 0].DST_PORT.value_counts(); print((vc / vc.sum()).head(10).round(4).to_dict())
    print(f"{name}: share of Other with DST_PORT<1024: %.4f, of Miner: %.4f" % ((d[d.y == 0].DST_PORT < 1024).mean(), (d[d.y == 1].DST_PORT < 1024).mean()))
    print(f"{name}: Miner on 443: {((d.y==1)&(d.DST_PORT==443)).sum()}  Other on 443: {((d.y==0)&(d.DST_PORT==443)).sum()}")
    print(f"{name}: SRC_PORT<1024 share Miner %.4f Other %.4f" % ((d[d.y==1].SRC_PORT<1024).mean(), (d[d.y==0].SRC_PORT<1024).mean()))

known = {3333, 4444, 5555, 7777, 9999, 14444, 14433, 12433, 20535, 1800, 8888, 13333, 15555, 17777, 23333, 14443, 8008, 24443, 3334, 3335, 10128, 10001, 20580, 25, 700, 1883, 8080, 80}
s = ev.DST_PORT.isin(known - {80, 25, 8080}).astype(int)
print("\n=== rule 'DST_PORT in known mining ports (excl 80/25/8080)' on eval: F1 %.4f P %.4f R %.4f" % (
    f1_score(ev.y, s), (ev.y[s == 1]).mean(), s[ev.y == 1].mean()))

# timing artifact checks
print("\n=== timing artifact: ppi_t0_offset_ms quantiles per class (eval)")
print(ev.groupby("y").ppi_t0_offset_ms.quantile([.01, .5, .99]).unstack())
print("share of rows with TIME_FIRST microsecond%1000==0 per class (eval):", ev.groupby("y").tf_us.apply(lambda x: (x == 0).mean()).to_dict())
print("share ppi_t0 us%1000==0 per class (eval):", ev.groupby("y").ppi_t0_us.apply(lambda x: (x == 0).mean()).to_dict())

# duplicates
print("\n=== duplicates")
for name, d in [("design", des), ("eval", ev)]:
    print(name, "exact full-row dup share %.4f | content dup (excl. times, SRC_PORT) share %.4f | per class content dup:" % (
        d.h_full.duplicated().mean(), d.h_content.duplicated().mean()), d.groupby("y").h_content.apply(lambda x: x.duplicated().mean()).round(4).to_dict())
    lab = d.groupby("h_content").y.nunique()
    print(name, "content groups with conflicting labels:", int((lab > 1).sum()), "rows affected:", int(d.h_content.isin(lab[lab > 1].index).sum()))
ins = ev.h_content.isin(set(des.h_content))
print("eval rows whose content (excl times/src port) appears in design: %.4f; per class:" % ins.mean(), ev.groupby("y").apply(lambda x: x.h_content.isin(set(des.h_content)).mean()).round(4).to_dict())
ins2 = ev.h_content_sp.isin(set(des.h_content_sp))
print("... including SRC_PORT: %.4f" % ins2.mean())
dm = des.groupby("h_content").y.mean()
s = ev.h_content.map(dm)
m = s.notna()
print("memorisation lookup on overlapping eval rows: n=%d, acc %.4f" % (m.sum(), ((s[m] > .5).astype(int) == ev.y[m]).mean()))
print("hour-of-day per class share (eval):"); print(pd.crosstab(ev.hour, ev.y, normalize="columns").round(3).T.to_string())
