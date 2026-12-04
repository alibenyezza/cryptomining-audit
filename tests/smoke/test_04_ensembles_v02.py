from sklearn.ensemble import VotingClassifier
from sklearn.metrics import average_precision_score

from cryptoaudit.features import make_views
from cryptoaudit.pipeline import tuned_models


def test_04_ensembles_v02(small):
    tune, valid = small
    X_tune, X_valid = make_views(tune)["behaviour_seq"], make_views(valid)["behaviour_seq"]
    base = tuned_models(list(make_views(tune.head(5))["behaviour"].columns), list(X_tune.columns))
    voting = VotingClassifier([(k, base[k]) for k in ["logreg", "forest", "hgb"]], voting="soft")
    score = voting.fit(X_tune, tune["y"]).predict_proba(X_valid)[:, 1]
    assert average_precision_score(valid["y"], score) > 0.95
