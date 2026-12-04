"""M1/M2 - Features. Every function here works row by row (no statistics learned from other rows),
so it can run before the split without leaking information. Anything fitted lives in the Pipeline."""
import numpy as np
import pandas as pd

N_PKT = 30
TCP_BITS = {"fin": 1, "syn": 2, "rst": 4, "psh": 8}  # ACK is always set and URG never: dropped

LEN = [f"len{j}" for j in range(N_PKT)]
DIR = [f"dir{j}" for j in range(N_PKT)]
FLG = [f"flg{j}" for j in range(N_PKT)]
IAT = [f"iat{j}" for j in range(N_PKT - 1)]


def summary_features(df):
    """Behaviour view: counters, duration, TCP flags and statistics of the first 30 packets. No ports."""
    f = pd.DataFrame(index=df.index)
    for c in ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV"]:
        f[f"log_{c.lower()}"] = np.log1p(df[c])
    f["log_duration"] = np.log1p(df["duration"])
    f["bytes_ratio"] = df["BYTES"] / (df["BYTES"] + df["BYTES_REV"] + 1)
    f["packets_ratio"] = df["PACKETS"] / (df["PACKETS"] + df["PACKETS_REV"])
    f["log_avg_len_fwd"] = np.log1p(df["BYTES"] / df["PACKETS"].clip(lower=1))
    f["log_avg_len_rev"] = np.log1p(df["BYTES_REV"] / df["PACKETS_REV"].clip(lower=1))
    for name, bit in TCP_BITS.items():
        f[f"flag_{name}"] = (df["TCP_FLAGS"] & bit > 0).astype(int)
        f[f"flag_rev_{name}"] = (df["TCP_FLAGS_REV"] & bit > 0).astype(int)

    lengths = df[LEN].to_numpy(float)
    directions = df[DIR].to_numpy(float)
    flags = df[FLG].to_numpy(float)
    gaps = np.clip(df[IAT].to_numpy(float), 0, None)  # a few gaps are slightly negative (clock jitter)
    fwd = np.where(directions == 1, lengths, np.nan)
    rev = np.where(directions == -1, lengths, np.nan)

    f["ppi_n"] = df["ppi_n"]
    f["first_dir"] = directions[:, 0]
    f["client_share"] = np.nanmean(directions == 1, axis=1, where=np.isfinite(directions))
    f["dir_changes"] = (np.diff(directions, axis=1) != 0).sum(axis=1, where=np.isfinite(np.diff(directions, axis=1)))
    f["psh_share"] = np.nanmean((np.nan_to_num(flags).astype("int64") & 8) > 0, axis=1, where=np.isfinite(flags))
    with np.errstate(all="ignore"):
        f["len_fwd_mean"] = np.nanmean(fwd, axis=1)
        f["len_fwd_max"] = np.nanmax(fwd, axis=1)
        f["len_rev_mean"] = np.nanmean(rev, axis=1)
        f["len_rev_max"] = np.nanmax(rev, axis=1)
        f["len_std"] = np.nanstd(lengths, axis=1)
        f["log_iat_mean"] = np.log1p(np.nanmean(gaps, axis=1))
        f["log_iat_median"] = np.log1p(np.nanmedian(gaps, axis=1))
        f["log_iat_max"] = np.log1p(np.nanmax(gaps, axis=1))
        f["log_iat_std"] = np.log1p(np.nanstd(gaps, axis=1))
    return f


def sequence_features(df):
    """Raw first-30-packet sequences (sizes, directions, gaps). Missing positions stay NaN."""
    return df[LEN + DIR + IAT].copy()


def make_views(df):
    """Returns the feature tables used in the project."""
    summary = summary_features(df)
    return {
        "port": df[["DST_PORT"]].copy(),
        "behaviour": summary,
        "behaviour_seq": pd.concat([summary, sequence_features(df)], axis=1),
    }
