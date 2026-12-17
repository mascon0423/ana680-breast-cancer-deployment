"""Retrain Assignment 1's winning XGBoost configuration and save model.pkl."""

import hashlib
import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from model_config import FEATURES


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Breast_Cancer_Data.csv"


def train():
    data = pd.read_csv(
        DATA_PATH, header=None, names=["sample_id", *FEATURES, "class"],
        na_values="?",
    )
    if len(data) != 699 or not data.index.equals(pd.RangeIndex(699)):
        raise ValueError("Expected the original UCI dataset: 699 rows and 11 columns.")
    data[FEATURES + ["class"]] = data[FEATURES + ["class"]].apply(
        pd.to_numeric, errors="raise"
    )
    if not (data[FEATURES].isna() | data[FEATURES].isin(range(1, 11))).all().all():
        raise ValueError("Observed feature values must be integers from 1 to 10.")
    if not data["class"].isin([2, 4]).all():
        raise ValueError("Expected class 2 (benign) or class 4 (malignant).")
    data = data.dropna(subset=FEATURES)
    if len(data) != 683:
        raise ValueError("Expected 683 complete records after removing 16 missing rows.")
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["class"].astype(int),
        test_size=0.25, stratify=data["class"], random_state=42,
    )
    assert set(X_train.index).isdisjoint(X_test.index)
    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=42, n_jobs=2,
    )
    model.fit(X_train, y_train.map({2: 0, 4: 1}))
    predicted = 2 + 2 * model.predict(X_test)
    matrix = confusion_matrix(y_test, predicted, labels=[2, 4])
    accuracy = float(accuracy_score(y_test, predicted))
    assert matrix.sum() == 171 and abs(accuracy - matrix.trace() / 171) < 1e-12
    model_bytes = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    (ROOT / "model.pkl").write_bytes(model_bytes)
    metadata = {
        "algorithm": "XGBoost", "features": FEATURES,
        "class_mapping": {"0": "benign (2)", "1": "malignant (4)"},
        "raw_rows": 699, "complete_rows": 683, "removed_missing_rows": 16,
        "training_rows": len(X_train), "test_rows": len(X_test),
        "test_size": 0.25, "random_state": 42,
        "accuracy": accuracy, "confusion_matrix": matrix.tolist(),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "dataset_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "versions": {"Python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "source": "https://doi.org/10.24432/C5HP4Z",
        "selection": "Highest Assignment 1 holdout accuracy; original settings retained without augmentation or hyperparameter tuning.",
    }
    (ROOT / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved model.pkl: XGBoost, {accuracy:.2%} test accuracy")
    print("Confusion matrix (actual rows / predicted columns; order [2, 4]):")
    print(matrix)


if __name__ == "__main__":
    train()
