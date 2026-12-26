"""Compare the models, select the best by cross-validation and evaluate on the test set.

Usage: python src/train.py [--jobs 4]      (run python src/tune.py first)

Protocol (fixed before looking at the test set):
1. comparison with repeated cross-validation, training set only;
2. the highest mean cross-validated ROC AUC wins;
3. decision thresholds come from out-of-fold training predictions;
4. the test set is used at the end, only to report performance.
"""
import argparse
import json
import time

import joblib
import pandas as pd
import sklearn
from joblib import parallel_backend
from sklearn.model_selection import (
    RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
)

from water_potability.data import (
    FEATURES, MODELS_DIR, RESULTS_DIR, SEED, load_data, split_data,
)
from water_potability.evaluation import (
    SCORING, best_threshold, bootstrap_ci, default_threshold, metrics,
    out_of_fold_scores, scores, threshold_for_precision,
)
from water_potability.models import baseline_models, build_tuned, make_ensemble

# Different folds from the search, to reduce optimism in the comparison.
COMPARISON_SEED = 2024


def load_tuned():
    files = sorted((RESULTS_DIR / "tuning").glob("*.json"))
    if len(files) != 5:
        raise SystemExit("Run first: python src/tune.py")
    items = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return {i["model"]: build_tuned(i["model"], i["params"]) for i in items}


def compare(models, X, y, jobs):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=COMPARISON_SEED)
    rows = []
    for name, model in models.items():
        start = time.time()
        with parallel_backend("threading"):
            r = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=jobs,
                               error_score="raise")
        rows += [{"model": name, "fold": i, **{s: r[f"test_{s}"][i] for s in SCORING}}
                 for i in range(cv.get_n_splits())]
        print(f"{name}: AUC={r['test_roc_auc'].mean():.4f} "
              f"acc={r['test_accuracy'].mean():.4f} ({time.time() - start:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    X_train, X_test, y_train, y_test = split_data(load_data())
    tuned = load_tuned()
    models = {**baseline_models(), **tuned, "Ensemble": make_ensemble(tuned)}

    folds = compare(models, X_train, y_train, args.jobs)
    folds.to_csv(RESULTS_DIR / "cv_comparison.csv", index=False)
    means = folds.groupby("model")["roc_auc"].mean()
    winner = means.idxmax()
    print("Selected by cross-validation:", winner, flush=True)

    to_save = {"RandomForest": "RandomForestModel", "XGBoost": "XGBoostModel",
               winner: "BestModel"}
    cv = StratifiedKFold(5, shuffle=True, random_state=COMPARISON_SEED)
    report = {"selected": winner, "n_train": len(y_train), "n_test": len(y_test),
              "default_threshold": {}, "tuned_threshold": {}, "high_precision": {}, "ci95": {}}
    test_scores = pd.DataFrame({"y": y_test})
    MODELS_DIR.mkdir(exist_ok=True)
    for name, model in models.items():
        model.fit(X_train, y_train)
        s = scores(model, X_test)
        t0 = default_threshold(model)
        test_scores[name] = s
        report["default_threshold"][name] = metrics(y_test, s, t0)
        report["ci95"][name] = bootstrap_ci(y_test, s, t0)
        if name not in to_save:
            continue
        oof = out_of_fold_scores(model, X_train, y_train, cv, n_jobs=args.jobs)
        t = best_threshold(y_train, oof)
        report["tuned_threshold"][name] = metrics(y_test, s, t)
        tp = threshold_for_precision(y_train, oof)
        report["high_precision"][name] = None if tp is None else metrics(y_test, s, tp)
        joblib.dump({"name": name, "model": model, "features": FEATURES,
                     "default_threshold": t0, "balanced_threshold": t,
                     "high_precision_threshold": tp,
                     "sklearn_version": sklearn.__version__},
                    MODELS_DIR / f"{to_save[name]}.joblib", compress=3)
    test_scores.to_csv(RESULTS_DIR / "test_scores.csv", index=False)
    (RESULTS_DIR / "test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(report["default_threshold"]).T.drop(columns="confusion").to_string())


if __name__ == "__main__":
    main()
