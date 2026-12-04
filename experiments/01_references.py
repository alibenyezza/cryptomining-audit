# %% [markdown]
# # 01_references - majority class and destination-port shortcut
# Floor and shortcut references for every later model. Design note: `journal/01_references.md`.

# %%
from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import describe_folds, evaluate_models, time_cv, tuning_validation_split
from cryptoaudit.features import make_views
from cryptoaudit.pipeline import PortRule, dummy

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
cv = time_cv(tune)
X_tune, y_tune = make_views(tune)["port"], tune["y"].to_numpy()
X_valid, y_valid = make_views(valid)["port"], valid["y"].to_numpy()
describe_folds(tune, cv)

# %%
references = {
    "dummy": dummy(),
    "port_lookup": PortRule(as_rule=False),
    "port_rule": PortRule(threshold=0.9, min_count=50),
}
evaluate_models(references, X_tune, y_tune, X_valid, y_valid, cv, "01_references", valid["session"])
