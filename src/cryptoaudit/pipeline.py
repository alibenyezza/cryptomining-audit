"""M2 - Models: reference predictors, the baseline and the AutoML v0.1 search space."""
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from . import SEED


class PortRule(BaseEstimator, ClassifierMixin):
    """Shortcut reference. Learns on the training fold the share of Miner flows per destination port.
    as_rule=True: score 1 for ports with more than `threshold` Miner share (and at least `min_count` flows), else 0.
    as_rule=False: score = smoothed Miner share of the port (unseen port -> training prior)."""

    def __init__(self, threshold=0.9, min_count=50, as_rule=True):
        self.threshold = threshold
        self.min_count = min_count
        self.as_rule = as_rule

    def fit(self, X, y):
        port = pd.Series(np.asarray(X)[:, 0])
        stats = pd.Series(np.asarray(y)).groupby(port).agg(["sum", "size"])
        self.rate_ = (stats["sum"] + 1) / (stats["size"] + 2)
        self.flagged_ = set(stats.index[(stats["size"] >= self.min_count) & (self.rate_ > self.threshold)])
        self.prior_ = float(np.mean(y))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        port = pd.Series(np.asarray(X)[:, 0])
        if self.as_rule:
            p = port.isin(self.flagged_).astype(float).to_numpy()
        else:
            p = port.map(self.rate_).fillna(self.prior_).to_numpy(float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ColumnSubset(BaseEstimator, TransformerMixin):
    """Keeps a list of columns; the list itself is a hyperparameter of the AutoML search."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        return X if self.columns is None else X[self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_ if self.columns is None else self.columns, dtype=object)


def dummy():
    return DummyClassifier(strategy="prior")


def logistic_baseline(C=1.0, class_weight="balanced"):
    """Baseline: L2 logistic regression on the behaviour view. Imputation and scaling are fitted inside the
    Pipeline, so only on the training part of each fold."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000, random_state=SEED)),
    ])


def automl_pipeline(summary_cols):
    return Pipeline([
        ("columns", ColumnSubset(summary_cols)),
        ("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)),
        ("scale", StandardScaler()),
        ("select", "passthrough"),
        ("model", LogisticRegression()),
    ])


def automl_space(summary_cols, all_cols):
    """AutoML v0.1 search space: feature set, missing values, scaling, automatic feature selection, model family
    and its hyperparameters. Linear models get imputation (0 + missing indicators) and scaling; tree models keep
    NaN for the missing packet positions (scikit-learn trees handle them natively) and need no scaling."""
    views = [summary_cols, all_cols]
    imputer = SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)
    select = ["passthrough", SelectKBest(f_classif, k=10), SelectKBest(f_classif, k=25)]
    trees = {"columns__columns": views, "impute": ["passthrough"], "scale": ["passthrough"], "select": ["passthrough"]}
    return [
        {"columns__columns": views, "impute": [imputer], "scale": [StandardScaler()], "select": select,
         "model": [LogisticRegression(max_iter=3000, random_state=SEED)],
         "model__C": loguniform(1e-3, 1e2), "model__class_weight": [None, "balanced"]},
        {**trees, "model": [DecisionTreeClassifier(random_state=SEED)],
         "model__max_depth": [4, 8, 12, 16, None], "model__min_samples_leaf": randint(1, 200)},
        {**trees, "model": [RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED)],
         "model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5, 20],
         "model__max_features": ["sqrt", 0.3]},
        {**trees, "model": [HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)],
         "model__learning_rate": loguniform(0.02, 0.3), "model__max_leaf_nodes": [15, 31, 63],
         "model__max_iter": [100, 300], "model__l2_regularization": [0.0, 1.0]},
    ]


def one_standard_error(cv_results):
    """refit rule for GridSearchCV: among the configurations whose mean CV score is within one standard error of
    the best one, keep the most regularised (smallest C). Prefers the simpler, more stable model when the score
    has reached a plateau."""
    res = pd.DataFrame(cv_results)
    best = res["mean_test_score"].idxmax()
    n_folds = len([c for c in res.columns if c.startswith("split") and c.endswith("_test_score")])
    limit = res.loc[best, "mean_test_score"] - res.loc[best, "std_test_score"] / np.sqrt(n_folds)
    candidates = res[res["mean_test_score"] >= limit]
    return int(candidates.sort_values(["param_model__C", "mean_test_score"], ascending=[True, False]).index[0])


def tuned_models(summary_cols, all_cols):
    """Best configuration of each family found by 03_automl_v01 (randomized search on the Dec-Jan CV)."""
    base = automl_pipeline(summary_cols)
    tree = {"impute": "passthrough", "scale": "passthrough", "select": "passthrough"}
    return {
        "logreg": clone(base).set_params(columns__columns=all_cols, impute=SimpleImputer(
            strategy="constant", fill_value=0, add_indicator=True), scale=StandardScaler(),
            model=LogisticRegression(C=1.0844, max_iter=3000, random_state=SEED)),
        "tree": clone(base).set_params(columns__columns=summary_cols, **tree, model=DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=137, random_state=SEED)),
        "forest": clone(base).set_params(columns__columns=summary_cols, **tree, model=RandomForestClassifier(
            n_estimators=100, max_depth=16, max_features=0.3, min_samples_leaf=1, n_jobs=-1, random_state=SEED)),
        "hgb": clone(base).set_params(columns__columns=all_cols, **tree, model=HistGradientBoostingClassifier(
            learning_rate=0.2763, max_leaf_nodes=31, max_iter=300, l2_regularization=0.0, early_stopping=False,
            random_state=SEED)),
    }
