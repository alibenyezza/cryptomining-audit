from sklearn.metrics import average_precision_score

from cryptoaudit.features import make_views
from cryptoaudit.pipeline import PortRule


def test_01_references(small):
    tune, valid = small
    model = PortRule(as_rule=False).fit(make_views(tune)["port"], tune["y"])
    score = model.predict_proba(make_views(valid)["port"])[:, 1]
    assert len(score) == len(valid)
    assert average_precision_score(valid["y"], score) > 0.9
