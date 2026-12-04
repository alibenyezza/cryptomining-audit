# %% [markdown]
# # 03_automl_v01 - first AutoML pipeline (behaviour view, no ports)
# One scikit-learn Pipeline; a randomized search chooses, on the time-ordered CV of Dec-Jan:
# the feature set (31 summary features, or + the raw 30-packet sequences), automatic feature selection,
# scaling, the model family and its hyperparameters. February only confirms. Design note: `journal/03_automl_v01.md`.

# %%
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from cryptoaudit import SEED
from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import PR_AUC, evaluate_models, time_cv, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import automl_pipeline, automl_space

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
cv = time_cv(tune)
X_tune, y_tune = make_views(tune)["behaviour_seq"], tune["y"].to_numpy()
X_valid, y_valid = make_views(valid)["behaviour_seq"], valid["y"].to_numpy()
summary_cols = list(make_views(tune.head(5))["behaviour"].columns)
all_cols = list(X_tune.columns)
len(summary_cols), len(all_cols)

# %% [markdown]
# ## Randomized search (40 configurations x 5 time folds)

# %%
search = RandomizedSearchCV(
    automl_pipeline(summary_cols), automl_space(summary_cols, all_cols), n_iter=40, cv=cv, scoring=PR_AUC,
    return_train_score=True, n_jobs=-1, random_state=SEED,
)
search.fit(X_tune, y_tune)
res = pd.DataFrame(search.cv_results_)
res["family"] = res["param_model"].map(lambda m: type(m).__name__)
res["features"] = res["param_columns__columns"].map(lambda c: "summary" if len(c) == len(summary_cols) else "summary+seq")
res["selection"] = res["param_select"].map(lambda s: "none" if s == "passthrough" else f"k={s.k}")
cols = ["family", "features", "selection", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time"]
res.sort_values("mean_test_score", ascending=False)[cols].head(15).round(4)

# %% [markdown]
# ## Best configuration of each model family

# %%
best_rows = res.loc[res.groupby("family")["mean_test_score"].idxmax()].sort_values("mean_test_score", ascending=False)
best_rows[cols].round(4)

# %%
best_per_family = {row.family: clone(search.estimator).set_params(**row.params) for row in best_rows.itertuples()}
chosen = {name: {k: v for k, v in est.get_params().items() if k.startswith("model__") and k.count("__") == 1}
          for name, est in best_per_family.items()}
pd.DataFrame(chosen).T

# %% [markdown]
# ## Best of each family: CV on Dec-Jan and confirmation on February

# %%
evaluate_models(best_per_family, X_tune, y_tune, X_valid, y_valid, cv, "03_automl_v01", valid["session"], n_jobs=5)
