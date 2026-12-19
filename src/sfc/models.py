"""Model constructors, so every notebook fits exactly the same specifications."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def make_logit():
    """Standardisation followed by a logistic regression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(**config.LOGIT_PARAMS)),
    ])


def make_boosting():
    """Histogram gradient boosting with the project's fixed hyperparameters."""
    return HistGradientBoostingClassifier(**config.BOOSTING_PARAMS)


MAKERS = {"Logistic": make_logit, "Boosting": make_boosting}
