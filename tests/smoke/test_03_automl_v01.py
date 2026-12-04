from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from cryptoaudit.features import make_views
from cryptoaudit.pipeline import automl_pipeline


def test_03_automl_v01(small):
    tune, valid = small
    X_tune, X_valid = make_views(tune)["behaviour_seq"], make_views(valid)["behaviour_seq"]
    model = automl_pipeline(list(X_tune.columns)).set_params(
        impute="passthrough", scale="passthrough", model=HistGradientBoostingClassifier(random_state=42))
    score = model.fit(X_tune, tune["y"]).predict_proba(X_valid)[:, 1]
    assert len(score) == len(valid)
    assert average_precision_score(valid["y"], score) > 0.95
