"""Leakage guards of the protocol (run on the real design file)."""
from pathlib import Path

import numpy as np
import pandas as pd

from cryptoaudit import PROJECT_ROOT
from cryptoaudit.data import deduplicate, load_design
from cryptoaudit.evaluate import GAP_HOURS, recall_at_fpr, time_cv
from cryptoaudit.features import make_views, summary_features


def test_deduplication_leaves_one_copy_per_flow():
    dedup = deduplicate(load_design().head(200_000))
    assert dedup["content_id"].is_unique
    assert dedup["t_first"].is_monotonic_increasing


def test_tuning_and_validation_are_disjoint(small):
    tune, valid = small
    assert tune["t_first"].max() < valid["t_first"].min()
    assert pd.to_datetime(valid["t_first"], unit="s").min() >= pd.Timestamp("2022-02-01")
    assert not set(tune["content_id"]) & set(valid["content_id"])
    assert not set(tune["session"]) & set(valid["session"])


def test_time_folds_look_only_at_the_past_and_are_purged(small):
    tune, _ = small
    t, sessions = tune["t_first"].to_numpy(), tune["session"].to_numpy()
    for train_idx, valid_idx in time_cv(tune).split(tune):
        assert t[train_idx].max() <= t[valid_idx].min() - GAP_HOURS * 3600
        assert not set(sessions[train_idx]) & set(sessions[valid_idx])


def test_features_are_row_wise(small):
    tune, _ = small
    pd.testing.assert_frame_equal(summary_features(tune).iloc[:1000], summary_features(tune.iloc[:1000]))


def test_no_port_and_no_raw_time_in_behaviour_view(small):
    tune, _ = small
    cols = set(make_views(tune)["behaviour_seq"].columns)
    assert not cols & {"DST_PORT", "SRC_PORT", "t_first", "TIME_FIRST", "TIME_LAST", "session", "content_id"}


def test_recall_at_fpr_on_a_toy_example():
    y = np.array([0] * 1000 + [1] * 10)
    score = np.r_[np.zeros(998), 0.95, 0.95, np.linspace(0.5, 1, 10)]
    # two benign flows score 0.95 (0.2% FPR), so the threshold must stay above 0.95: only 1 miner of 10 is caught
    assert recall_at_fpr(y, score) == 0.1


def test_march_file_is_only_read_by_the_march_test():
    files = list((PROJECT_ROOT / "experiments").glob("*.py")) + [PROJECT_ROOT / "data" / "eda.py"]
    for f in files:
        if f.name == "07_march_test.py":
            continue
        text = Path(f).read_text(encoding="utf-8")
        assert "evaluation.parquet" not in text and "test.parquet" not in text \
            and "dataset_evaluation" not in text, f"{f.name} reads March"
