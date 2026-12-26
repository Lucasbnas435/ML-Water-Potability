"""Data loading, validation and splitting."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "src" / "dataset" / "water_potability.csv"
MODELS_DIR = ROOT / "src" / "models"
RESULTS_DIR = ROOT / "src" / "results"
FIGURES_DIR = ROOT / "src" / "docs" / "figures"

TARGET = "Potability"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]
SEED = 42
TEST_SIZE = 0.2


def load_data(path=DATA_PATH):
    """Read the CSV and validate its schema. Missing values are NOT filled here."""
    df = pd.read_csv(path)
    if list(df.columns) != FEATURES + [TARGET]:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("The target must contain only 0 and 1.")
    return df


def split_data(df, seed=SEED):
    """Stratified 80/20 split with a fixed seed.

    The whole project uses this function, so every model is evaluated on
    exactly the same test samples.
    """
    return train_test_split(
        df[FEATURES], df[TARGET],
        test_size=TEST_SIZE, stratify=df[TARGET], random_state=seed,
    )
