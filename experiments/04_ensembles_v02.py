# %% [markdown]
# # 04_ensembles_v02 - bagging and soft voting (Lab 6, part II; AutoML version 0.2)
# Base models: the best configuration of each family found by 03 (`tuned_models`). Same protocol: choices on the
# Dec-Jan purged time CV, February only confirms. Design note: `journal/04_ensembles_v02.md`.

# %%
import pandas as pd
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from cryptoaudit import SEED
from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import PR_AUC, evaluate_models, time_cv, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import automl_pipeline, tuned_models

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
cv = time_cv(tune)
X_tune, y_tune = make_views(tune)["behaviour_seq"], tune["y"].to_numpy()
X_valid, y_valid = make_views(valid)["behaviour_seq"], valid["y"].to_numpy()
summary_cols = list(make_views(tune.head(5))["behaviour"].columns)
base = tuned_models(summary_cols, list(X_tune.columns))

# %% [markdown]
# ## Bagging of the tuned decision tree: grid search on the number of trees and the bootstrap size

# %%
bagging = automl_pipeline(summary_cols).set_params(
    impute="passthrough", scale="passthrough",
    model=BaggingClassifier(DecisionTreeClassifier(max_depth=12, min_samples_leaf=137, random_state=SEED),
                            n_jobs=-1, random_state=SEED))
grid = GridSearchCV(bagging, {"model__n_estimators": [20, 50], "model__max_samples": [0.5, 1.0]},
                    cv=cv, scoring=PR_AUC, n_jobs=1)
grid.fit(X_tune, y_tune)
pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "std_test_score"]].round(4)

# %% [markdown]
# ## Soft voting of three different families (linear, bagged trees, boosted trees)
# Stacking was removed in step 3: its inner KFold split sessions (AI_AUDIT, flaw 11).

# %%
members = [("logreg", base["logreg"]), ("forest", base["forest"]), ("hgb", base["hgb"])]
ensembles = {
    "bagging_tree": grid.best_estimator_,
    "soft_voting": VotingClassifier(members, voting="soft"),
}
evaluate_models(ensembles, X_tune, y_tune, X_valid, y_valid, cv, "04_ensembles_v02", valid["session"], n_jobs=5)
