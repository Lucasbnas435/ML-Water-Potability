"""Metrics, decision thresholds and confidence intervals."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

SCORING = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]


def scores(model, X):
    """Continuous score for class 1 (probability, or margin for the SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(model):
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def out_of_fold_scores(model, X, y, cv, n_jobs=1):
    """Score each sample with a model that did NOT see it during training."""
    def fit_score(train, valid):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        return valid, scores(fitted, X.iloc[valid])

    out = np.empty(len(y))
    for valid, s in Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(fit_score)(tr, va) for tr, va in cv.split(X, y)):
        out[valid] = s
    return out


def best_threshold(y, score):
    """Threshold maximizing balanced accuracy (use only with OOF scores)."""
    grid = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 193)))
    values = [balanced_accuracy_score(y, score >= t) for t in grid]
    return float(grid[int(np.argmax(values))])


def threshold_for_precision(y, score, target=0.70, min_predictions=50):
    """Lowest threshold reaching the target precision for 'potable', or None."""
    y, score = np.asarray(y), np.asarray(score)
    thresholds, first = np.unique(np.sort(score), return_index=True)
    predicted = len(y) - first  # samples with score >= threshold
    hits = np.cumsum(y[np.argsort(score, kind="stable")][::-1])[::-1][first]
    ok = (predicted >= min_predictions) & (hits / predicted >= target)
    return float(thresholds[ok][0]) if ok.any() else None


def metrics(y, score, threshold):
    pred = np.asarray(score) >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "precision_1": precision_score(y, pred, zero_division=0),
        "recall_1": recall_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "confusion": confusion_matrix(y, pred).tolist(),
    }


def bootstrap_ci(y, score, threshold, n=1000, seed=42):
    """95% intervals from resampling the test set."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    rows = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        pred = score[i] >= threshold
        rows.append([accuracy_score(y[i], pred),
                     balanced_accuracy_score(y[i], pred),
                     roc_auc_score(y[i], score[i])])
    low, high = np.percentile(rows, [2.5, 97.5], axis=0)
    names = ["accuracy", "balanced_accuracy", "roc_auc"]
    return {k: [float(a), float(b)] for k, a, b in zip(names, low, high)}
