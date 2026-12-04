# %% [markdown]
# # Audit of 01_references (read-only: opens the stored skore reports, never re-evaluates)

# %%
from cryptoaudit.evaluate import open_project

project = open_project()
summary = project.summarize().frame()
mine = summary[summary["key"].str.startswith("01_references-")]
mine[["key", "report_type", "date"]]

# %%
reports = {key: project.get(rid) for key, rid in zip(mine["key"], mine.index.get_level_values("id"))}
{key: report.checks.summarize().frame() for key, report in reports.items()}

# %%
{key: report.metrics.summarize().frame() for key, report in reports.items()}
