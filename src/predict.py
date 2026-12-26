"""Classify samples from a CSV file with a saved model.

Usage: python src/predict.py samples.csv [--model BestModel] [--threshold balanced]

The CSV needs the 9 input columns; missing values are accepted.
Educational use only: do NOT use it to decide whether water is safe to drink.
"""
import argparse
import sys

import joblib
import pandas as pd

from water_potability.data import MODELS_DIR
from water_potability.evaluation import scores


def predict(df, bundle, threshold="default"):
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    limit = bundle[f"{threshold}_threshold"]
    if limit is None:
        raise ValueError(f"The model has no '{threshold}' threshold.")
    s = scores(bundle["model"], df[bundle["features"]])
    return pd.DataFrame({"score": s, "potable": (s >= limit).astype(int)}, index=df.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--model", default="BestModel",
                    choices=["BestModel", "RandomForestModel", "XGBoostModel"])
    ap.add_argument("--threshold", default="default",
                    choices=["default", "balanced", "high_precision"])
    args = ap.parse_args()
    # joblib runs code on load: only open trusted files.
    bundle = joblib.load(MODELS_DIR / f"{args.model}.joblib")
    out = predict(pd.read_csv(args.csv), bundle, args.threshold)
    out.to_csv(sys.stdout, index_label="sample", lineterminator="\n")


if __name__ == "__main__":
    main()
