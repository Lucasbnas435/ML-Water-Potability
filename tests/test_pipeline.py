"""Guarantees against data leakage and basic behaviour checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
from predict import predict
from water_potability.data import FEATURES, MODELS_DIR, load_data, split_data
from water_potability.evaluation import (
    best_threshold, metrics, out_of_fold_scores, scores, threshold_for_precision,
)
from water_potability.models import baseline_models, search_spaces


@pytest.fixture(scope="module")
def split():
    return split_data(load_data())


def test_load_keeps_missing_values():
    df = load_data()
    assert df.shape == (3276, 10)
    assert df[["ph", "Sulfate", "Trihalomethanes"]].isna().sum().tolist() == [491, 781, 162]


def test_split_is_disjoint_reproducible_and_stratified(split):
    X_tr, X_te, y_tr, y_te = split
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.005
    assert X_te.index.equals(split_data(load_data())[1].index)


@pytest.mark.parametrize("name", list(search_spaces()))
def test_imputer_learns_only_from_training(split, name):
    X_tr, _, y_tr, _ = split
    pipe = search_spaces()[name][0].fit(X_tr[:300], y_tr[:300])
    np.testing.assert_allclose(pipe["imputer"].statistics_, X_tr[:300].median())


def test_prediction_does_not_depend_on_other_test_rows(split):
    X_tr, X_te, y_tr, _ = split
    model = baseline_models()["QDA"].fit(X_tr, y_tr)
    np.testing.assert_allclose(scores(model, X_te)[:5], scores(model, X_te[:5]))


def test_shuffled_labels_give_chance_level(split):
    """With shuffled labels, an AUC far from 0.5 would indicate leakage."""
    X_tr, _, y_tr, _ = split
    y = pd.Series(np.random.default_rng(0).permutation(y_tr), index=y_tr.index)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = out_of_fold_scores(baseline_models()["QDA"], X_tr, y, cv)
    assert abs(metrics(y, oof, 0.5)["roc_auc"] - 0.5) < 0.05


def test_thresholds():
    y = np.array([0] * 100 + [1] * 100)
    s = np.r_[np.linspace(0, 0.6, 100), np.linspace(0.4, 1, 100)]
    assert 0.35 < best_threshold(y, s) < 0.65
    t = threshold_for_precision(y, s, target=0.9)
    assert metrics(y, s, t)["precision_1"] >= 0.9
    assert threshold_for_precision(y, 1 - s, target=0.99) is None


@pytest.mark.parametrize("name", ["BestModel", "RandomForestModel", "XGBoostModel"])
def test_saved_models_predict(split, name):
    bundle = joblib.load(MODELS_DIR / f"{name}.joblib")
    out = predict(split[1].head(20), bundle, "balanced")
    assert len(out) == 20 and set(out.potable) <= {0, 1}


def test_predict_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing columns"):
        predict(pd.DataFrame({"ph": [7.0]}), {"features": FEATURES})
