# %% [markdown]
# # 02_logreg_baseline - L2 logistic regression on the behaviour view (no ports)
# Baseline required by the project plan. Its two hyperparameters are tuned by grid search on the
# time-ordered CV of the tuning set (Dec-Jan); February only confirms. Design note: `journal/02_logreg_baseline.md`.

# %%
import pandas as pd
from sklearn.model_selection import GridSearchCV

from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import PR_AUC, evaluate_models, time_cv, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import logistic_baseline, one_standard_error

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
cv = time_cv(tune)
X_tune, y_tune = make_views(tune)["behaviour"], tune["y"].to_numpy()
X_valid, y_valid = make_views(valid)["behaviour"], valid["y"].to_numpy()
X_tune.shape, X_valid.shape

# %% [markdown]
# ## Grid search: regularisation strength C and class weighting
# Refit rule: the most regularised configuration within one standard error of the best mean CV score.

# %%
grid = GridSearchCV(
    logistic_baseline(),
    {"model__C": [0.001, 0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]},
    cv=cv, scoring=PR_AUC, return_train_score=True, refit=one_standard_error, n_jobs=-1,
)
grid.fit(X_tune, y_tune)
results = pd.DataFrame(grid.cv_results_)[["param_model__C", "param_model__class_weight", "mean_train_score",
                                          "mean_test_score", "std_test_score", "mean_fit_time"]]
results.sort_values("mean_test_score", ascending=False).round(4)

# %%
grid.best_params_

# %% [markdown]
# ## Tuned baseline: CV on Dec-Jan and confirmation on February

# %%
baseline = {"logreg": grid.best_estimator_}
evaluate_models(baseline, X_tune, y_tune, X_valid, y_valid, cv, "02_logreg_baseline", valid["session"])

# %% [markdown]
# ## What the baseline relies on (standardised coefficients, refit on the tuning set)

# %%
model = grid.best_estimator_
names = model[:-1].get_feature_names_out(X_tune.columns)
coefs = pd.Series(model[-1].coef_[0], index=names)
coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(12).round(3)
