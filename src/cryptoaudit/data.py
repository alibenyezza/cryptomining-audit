"""M1 - Data: read the CESNET-MINER22 CSV files, expand the packet sequences, remove duplicates."""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import PROJECT_ROOT, SEED

RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
ARCHIVE_URL = "https://zenodo.org/records/7189293/files/DeCryptoDatasets.tar.gz"
N_PKT = 30
SESSION_IDLE_SECONDS = 3600

CSV_COLUMNS = ["BYTES", "BYTES_REV", "TIME_FIRST", "TIME_LAST", "PACKETS", "PACKETS_REV", "DST_PORT", "SRC_PORT",
               "PROTOCOL", "TCP_FLAGS", "TCP_FLAGS_REV", "LABEL", "PPI_PKT_DIRECTIONS", "PPI_PKT_FLAGS",
               "PPI_PKT_LENGTHS", "PPI_PKT_TIMES"]
SCALARS = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DST_PORT", "SRC_PORT", "PROTOCOL", "TCP_FLAGS",
           "TCP_FLAGS_REV"]
CONTENT_KEY = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DST_PORT", "PROTOCOL", "TCP_FLAGS", "TCP_FLAGS_REV",
               "PPI_PKT_DIRECTIONS", "PPI_PKT_FLAGS", "PPI_PKT_LENGTHS"]


def extract_archive(archive=RAW / "DeCryptoDatasets.tar.gz"):
    with tarfile.open(archive) as tar:
        tar.extractall(RAW, filter="data")
    return RAW / "DeCryptoDatasets"


def split_array(column, as_time=False):
    parts = column.str.strip("[]").str.split("|", expand=True).reindex(columns=range(N_PKT))
    if as_time:
        cols = [pd.to_datetime(parts[j], format="ISO8601", errors="coerce") for j in range(N_PKT)]
        return np.column_stack([(c.astype("datetime64[ns]").astype("int64") / 1e9).where(c.notna()).to_numpy(float) for c in cols])
    return parts.apply(pd.to_numeric, errors="coerce").to_numpy(float)


def parse_chunk(chunk):
    out = pd.DataFrame({c: pd.to_numeric(chunk[c]).astype("int64") for c in SCALARS})
    first = pd.to_datetime(chunk["TIME_FIRST"], format="ISO8601")
    last = pd.to_datetime(chunk["TIME_LAST"], format="ISO8601")
    out["t_first"] = first.astype("datetime64[ns]").astype("int64") / 1e9
    out["duration"] = (last - first).dt.total_seconds()
    out["y"] = (chunk["LABEL"] == "Miner").astype("int8")

    lengths = split_array(chunk["PPI_PKT_LENGTHS"])
    directions = split_array(chunk["PPI_PKT_DIRECTIONS"])
    flags = split_array(chunk["PPI_PKT_FLAGS"])
    times = split_array(chunk["PPI_PKT_TIMES"], as_time=True)
    gaps = np.diff(times, axis=1) * 1000

    out["ppi_n"] = np.isfinite(lengths).sum(axis=1)
    seq = {}
    for j in range(N_PKT):
        seq[f"len{j}"] = lengths[:, j]
        seq[f"dir{j}"] = directions[:, j]
        seq[f"flg{j}"] = flags[:, j]
    for j in range(N_PKT - 1):
        seq[f"iat{j}"] = gaps[:, j]
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(seq)], axis=1)

    content = chunk[CONTENT_KEY].astype(str).agg(",".join, axis=1)
    out["content_id"] = pd.util.hash_pandas_object(content, index=False).to_numpy()
    return out


def build_parquet(csv_path, out_path, chunksize=250_000):
    parts = [parse_chunk(c) for c in pd.read_csv(csv_path, header=0, names=CSV_COLUMNS, dtype=str, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    return df


def load_design(path=PROCESSED / "design.parquet"):
    return pd.read_parquet(path).sort_values("t_first", kind="stable").reset_index(drop=True)


def add_sessions(df, max_idle=SESSION_IDLE_SECONDS):
    """Session id = flows of the same (source port, destination port) pair that follow each other with less
    than `max_idle` seconds of silence. The exporter cuts a long TCP connection into 300 s flows; this puts the
    pieces back together (no IP addresses are available, so this is a proxy for one connection of one host).
    Computed on the raw rows (before deduplication), without the label. Used only to group flows in the
    evaluation, never as a feature."""
    order = df.sort_values(["SRC_PORT", "DST_PORT", "t_first"], kind="stable")
    same_pair = order["SRC_PORT"].eq(order["SRC_PORT"].shift()) & order["DST_PORT"].eq(order["DST_PORT"].shift())
    idle = order["t_first"] - (order["t_first"] + order["duration"]).shift()
    starts = ~(same_pair & (idle <= max_idle))
    df = df.copy()
    df["session"] = pd.Series(starts.cumsum().to_numpy(), index=order.index).sort_index()
    return df


def deduplicate(df):
    """Keep the earliest flow of each content group (same flow once timestamps and source port are ignored).
    The label is not used, so no information from later validation folds enters this step."""
    return df.drop_duplicates("content_id", keep="first").reset_index(drop=True)


def time_sample(df, n, seed=SEED):
    """Random subsample that keeps the time order (makes the searches affordable on a laptop)."""
    if n >= len(df):
        return df
    idx = np.sort(np.random.default_rng(seed).choice(len(df), size=n, replace=False))
    return df.iloc[idx].reset_index(drop=True)


def load_dataset(n_rows=200_000, seed=SEED):
    """Design file -> sessions -> deduplicated, sorted by start time, sampled. Returns the frame (features are built
    from it with features.make_views) and the label vector y (1 = Miner)."""
    df = time_sample(deduplicate(add_sessions(load_design())), n_rows, seed)
    return df, df["y"].to_numpy()


def deduplicate_against(test, reference):
    """For the week-4 test: drop test flows that already appear (same content) in the design file, so that the
    March score is computed on the same kind of rows as the February validation."""
    return deduplicate(test)[lambda d: ~d["content_id"].isin(set(reference["content_id"]))].reset_index(drop=True)


if __name__ == "__main__":
    import sys

    folder = RAW / "DeCryptoDatasets"
    if not folder.exists():
        folder = extract_archive()
    build_parquet(folder / "decrypto_dataset_design.csv", PROCESSED / "design.parquet")
    if "--evaluation" in sys.argv:
        build_parquet(folder / "decrypto_dataset_evaluation.csv", PROCESSED / "evaluation.parquet")
