"""Parse CESNET-MINER22 CSVs into feature parquet files.
usage: python -I parse.py <csv> <out.parquet>"""
import sys, hashlib
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
N = 30
names = ["BYTES","BYTES_REV","TIME_FIRST","TIME_LAST","PACKETS","PACKETS_REV","DST_PORT","SRC_PORT",
         "PROTOCOL","TCP_FLAGS","TCP_FLAGS_REV","LABEL","DIR","FLG","LEN","TIMES"]

def arr(s, dtype):
    x = s.str.strip("[]").str.split("|", expand=True)
    x = x.reindex(columns=range(N))
    return x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

parts = []
for i, ch in enumerate(pd.read_csv(src, header=0, names=names, chunksize=250_000, dtype=str)):
    f = pd.DataFrame(index=ch.index)
    for c in ["BYTES","BYTES_REV","PACKETS","PACKETS_REV","DST_PORT","SRC_PORT","PROTOCOL","TCP_FLAGS","TCP_FLAGS_REV"]:
        f[c] = pd.to_numeric(ch[c]).astype("int64")
    tf = pd.to_datetime(ch["TIME_FIRST"], format="ISO8601")
    tl = pd.to_datetime(ch["TIME_LAST"], format="ISO8601")
    f["t_first"] = tf.astype("int64") / 1e9
    f["duration"] = (tl - tf).dt.total_seconds()
    f["y"] = (ch["LABEL"] == "Miner").astype("int8")
    d = arr(ch["DIR"], float); fl = arr(ch["FLG"], float); ln = arr(ch["LEN"], float)
    t = ch["TIMES"].str.strip("[]").str.split("|", expand=True).reindex(columns=range(N))
    tt = np.column_stack([pd.to_datetime(t[j], format="ISO8601", errors="coerce").astype("int64").where(t[j].notna()).to_numpy(dtype=float) / 1e9
                          if t[j].notna().any() else np.full(len(t), np.nan) for j in range(N)])
    f["ppi_n"] = np.isfinite(ln).sum(1)
    for j in range(N):
        f[f"len{j}"] = ln[:, j]; f[f"dir{j}"] = d[:, j]; f[f"flg{j}"] = fl[:, j]
    iat = np.diff(tt, axis=1) * 1000.0
    for j in range(N - 1):
        f[f"iat{j}"] = iat[:, j]
    f["ppi_t0_offset_ms"] = (tt[:, 0] - f["t_first"].to_numpy()) * 1000.0
    # microsecond-resolution check on PPI times (artifact detection)
    f["ppi_t0_us"] = np.round((tt[:, 0] * 1e6) % 1000)
    f["tf_us"] = np.round((f["t_first"].to_numpy() * 1e6) % 1000)
    # hashes for duplicate analysis
    nontime = ch[["BYTES","BYTES_REV","PACKETS","PACKETS_REV","DST_PORT","PROTOCOL","TCP_FLAGS","TCP_FLAGS_REV","DIR","FLG","LEN"]].astype(str).agg(",".join, axis=1)
    f["h_content"] = pd.util.hash_pandas_object(nontime, index=False).to_numpy()
    f["h_content_sp"] = pd.util.hash_pandas_object(nontime + "," + ch["SRC_PORT"], index=False).to_numpy()
    f["h_full"] = pd.util.hash_pandas_object(ch.astype(str).agg(",".join, axis=1), index=False).to_numpy()
    parts.append(f)
    print("chunk", i, len(f), flush=True)
df = pd.concat(parts, ignore_index=True)
df.to_parquet(out)
print(df.shape)
