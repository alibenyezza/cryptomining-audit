# %% [markdown]
# # Audit of 03_automl_v01 (read-only: opens the stored skore reports, never re-evaluates)

# %%
from cryptoaudit.evaluate import open_project

project = open_project()
summary = project.summarize().frame()
mine = summary[summary["key"].str.startswith("03_automl_v01-")]
mine[["key", "report_type", "date"]]

# %%
reports = {key: project.get(rid) for key, rid in zip(mine["key"], mine.index.get_level_values("id"))}
{key: report.checks.summarize().frame() for key, report in reports.items()}

# %%
{key: report.metrics.summarize().frame() for key, report in reports.items()}

# %% [markdown]
# ## February: benign flows that receive a (near) certain Miner score
# Diagnosis only: February labels are read after every choice was made.

# %%
import numpy as np

from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import tuning_validation_split

df, _ = load_dataset()
_, valid = tuning_validation_split(df)
rows = {}
for key, report in reports.items():
    if not key.endswith("-feb"):
        continue
    score = np.asarray(report.get_predictions(data_source="test", response_method="predict_proba"))
    other = valid["y"].to_numpy() == 0
    rows[key.split("-")[1]] = {"Other flows scored >= 0.999": int((score[other] >= 0.999).sum()),
                               "Other flows scored exactly 1.0": int((score[other] == 1.0).sum()),
                               "0.1% of Other flows": round(0.001 * other.sum(), 1)}
rows

# %%
hgb = reports["03_automl_v01-HistGradientBoostingClassifier-feb"]
score = np.asarray(hgb.get_predictions(data_source="test", response_method="predict_proba"))
false_alarms = valid[(valid["y"] == 0) & (score >= 0.999)]
{"flows": len(false_alarms), "sessions": false_alarms["session"].nunique(),
 "destination ports": false_alarms["DST_PORT"].value_counts().head(5).to_dict(),
 "median duration (s)": float(false_alarms["duration"].median()),
 "median packets (client, server)": (float(false_alarms["PACKETS"].median()), float(false_alarms["PACKETS_REV"].median())),
 "median packets of February miners": (float(valid.loc[valid.y == 1, "PACKETS"].median()),
                                       float(valid.loc[valid.y == 1, "PACKETS_REV"].median()))}
