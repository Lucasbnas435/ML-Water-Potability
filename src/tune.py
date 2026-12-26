"""Hyperparameter search using ONLY the training set.

Usage: python src/tune.py [--models "XGBoost" "RandomForest"] [--n-iter 25] [--jobs 3]
Each model writes src/results/tuning/<model>.json, so several processes can run
in parallel.
"""
import argparse
import json
import re
import time

from joblib import parallel_backend
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from water_potability.data import RESULTS_DIR, SEED, load_data, split_data
from water_potability.models import search_spaces


def slug(name):
    return re.sub(r"\W+", "_", name).strip("_").lower()


def main():
    spaces = search_spaces()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(spaces), default=list(spaces))
    ap.add_argument("--n-iter", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()

    X_train, _, y_train, _ = split_data(load_data())
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    (RESULTS_DIR / "tuning").mkdir(parents=True, exist_ok=True)
    for name in args.models:
        pipe, dist = spaces[name]
        start = time.time()
        with parallel_backend("threading"):
            s = RandomizedSearchCV(pipe, dist, n_iter=args.n_iter, scoring="roc_auc",
                                   cv=cv, random_state=SEED, n_jobs=args.jobs,
                                   refit=False).fit(X_train, y_train)
        best = {k: v.item() if hasattr(v, "item") else v for k, v in s.best_params_.items()}
        (RESULTS_DIR / "tuning" / f"{slug(name)}.json").write_text(json.dumps(
            {"model": name, "n_iter": args.n_iter, "cv_roc_auc": s.best_score_,
             "params": best}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: AUC={s.best_score_:.4f} ({time.time() - start:.0f}s) {best}", flush=True)


if __name__ == "__main__":
    main()
