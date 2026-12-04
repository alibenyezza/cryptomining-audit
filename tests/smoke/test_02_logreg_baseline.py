from sklearn.metrics import average_precision_score

from cryptoaudit.features import make_views
from cryptoaudit.pipeline import logistic_baseline


def test_02_logreg_baseline(small):
    tune, valid = small
    model = logistic_baseline(C=0.01, class_weight="balanced").fit(make_views(tune)["behaviour"], tune["y"])
    score = model.predict_proba(make_views(valid)["behaviour"])[:, 1]
    assert len(score) == len(valid)
    assert average_precision_score(valid["y"], score) > 0.9
