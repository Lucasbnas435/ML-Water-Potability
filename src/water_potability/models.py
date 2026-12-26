"""Models and search spaces.

Core rule: every step that LEARNS from data (median, mean, standard deviation...)
lives inside the Pipeline. During cross-validation it is refitted using only the
training part of each fold.
"""
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .data import SEED


def make_pipeline(model, scale=False, poly=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale or poly:
        steps.append(("scaler", StandardScaler()))
    if poly:
        steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
    return Pipeline(steps + [("model", model)])


def baseline_models():
    """Untuned reference models."""
    return {
        "Majority class": make_pipeline(DummyClassifier()),
        "Logistic regression": make_pipeline(LogisticRegression(), scale=True),
        "QDA": make_pipeline(QuadraticDiscriminantAnalysis()),
    }


def search_spaces():
    """{name: (pipeline, distributions)} for the random search."""
    indicator = {"imputer__add_indicator": [False, True]}
    forest = {
        "model__min_samples_leaf": randint(1, 12),
        "model__max_features": [2, 3, 5, 9],
        "model__class_weight": [None, "balanced"],
        **indicator,
    }
    return {
        "Quadratic logistic": (
            make_pipeline(LogisticRegression(max_iter=3000), poly=True),
            {"model__alpha": loguniform(0.1, 1000), **indicator}),
        "SVM (RBF)": (
            make_pipeline(SVC(random_state=SEED), scale=True),
            {"model__C": loguniform(0.1, 20), "model__gamma": loguniform(0.02, 0.5),
             "model__class_weight": [None, "balanced"], **indicator}),
        "RandomForest": (
            make_pipeline(RandomForestClassifier(n_estimators=100, random_state=SEED)),
            forest),
        "ExtraTrees": (
            make_pipeline(ExtraTreesClassifier(n_estimators=100, random_state=SEED)),
            forest),
        "XGBoost": (
            make_pipeline(XGBClassifier(random_state=SEED, n_jobs=1)),
            {"model__n_estimators": randint(100, 500),
             "model__learning_rate": loguniform(0.01, 0.1),
             "model__max_depth": randint(3, 12),
             "model__min_child_weight": randint(1, 15),
             "model__subsample": uniform(0.5, 0.5),
             "model__colsample_bytree": uniform(0.5, 0.5),
             "model__gamma": uniform(0, 5),
             "model__reg_lambda": loguniform(0.5, 20), **indicator}),
    }


def build_tuned(name, params):
    """Rebuild a pipeline with the hyperparameters found by the search.

    Forests use 100 trees during the search (speed) and 300 in the final model:
    adding trees only reduces variance, it does not cause overfitting.
    """
    pipe = search_spaces()[name][0].set_params(**params)
    if name in ("RandomForest", "ExtraTrees"):
        pipe.set_params(model__n_estimators=300)
    return pipe


def make_ensemble(tuned):
    """Average the probabilities of the tuned models.

    The SVM does not output probabilities, so it is calibrated (Platt) with
    cross-validation INSIDE the training data.
    """
    members = []
    for name, pipe in tuned.items():
        if name == "SVM (RBF)":
            pipe = CalibratedClassifierCV(pipe, cv=5, ensemble=False)
        members.append((name, pipe))
    return VotingClassifier(members, voting="soft")
