"""Dataset and model management shared by the API, the CLI trainer and Streamlit."""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split

from landmark_utils import feature_column_names

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")
DATA_FILE = os.path.join(DATA_DIR, "landmarks.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "sign_model.pkl")
METRICS_FILE = os.path.join(MODEL_DIR, "metrics.json")

_write_lock = threading.Lock()
_cache: dict = {"model": None, "mtime": None}


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def ensure_dataset_file() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["label"] + feature_column_names())


def append_samples(label: str, feature_rows: list) -> int:
    """Append one or more feature vectors for `label`. Returns rows written."""
    ensure_dataset_file()
    rows = [[label] + list(map(float, row)) for row in feature_rows]
    if not rows:
        return 0
    with _write_lock:
        with open(DATA_FILE, "a", newline="") as f:
            csv.writer(f).writerows(rows)
    return len(rows)


def load_dataset() -> pd.DataFrame:
    ensure_dataset_file()
    return pd.read_csv(DATA_FILE)


def dataset_summary() -> dict:
    df = load_dataset()
    if df.empty:
        return {"total": 0, "classes": 0, "counts": {}}
    counts = df["label"].value_counts().sort_index().to_dict()
    return {
        "total": int(len(df)),
        "classes": int(df["label"].nunique()),
        "counts": {str(k): int(v) for k, v in counts.items()},
    }


def delete_label(label: str) -> int:
    """Remove every sample of one label. Returns rows removed."""
    df = load_dataset()
    before = len(df)
    df = df[df["label"] != label]
    with _write_lock:
        df.to_csv(DATA_FILE, index=False)
    return before - len(df)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train(n_estimators: int = 300, test_size: float = 0.2,
          cross_validate: bool = True) -> dict:
    """Train a RandomForest on the dataset and persist it. Returns metrics."""
    df = load_dataset()
    if df.empty:
        raise ValueError("Dataset is empty - collect samples first.")
    if df["label"].nunique() < 2:
        raise ValueError("Collect at least two different signs before training.")

    counts = df["label"].value_counts()
    too_few = counts[counts < 5]
    if len(too_few):
        raise ValueError(
            "These signs have fewer than 5 samples: "
            + ", ".join(f"{k} ({v})" for k, v in too_few.items())
        )

    # .to_numpy() rather than .values: newer pandas can back columns with Arrow
    # arrays, which scikit-learn cannot index positionally.
    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32, na_value=0.0)
    y = df["label"].astype(str).to_numpy(dtype=object)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=None, n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    labels = list(model.classes_)

    metrics = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_estimators": n_estimators,
        "samples": int(len(df)),
        "classes": labels,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "report": classification_report(y_test, y_pred, output_dict=True,
                                        zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred,
                                             labels=labels).tolist(),
    }

    if cross_validate and int(counts.min()) >= 5:
        folds = min(5, int(counts.min()))
        scores = cross_val_score(
            RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1,
                                   random_state=42),
            X, y, cv=folds,
        )
        metrics["cv_folds"] = folds
        metrics["cv_mean_accuracy"] = round(float(scores.mean()), 4)
        metrics["cv_std"] = round(float(scores.std()), 4)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)

    _cache["model"] = None  # force reload on next predict
    return metrics


def load_metrics() -> dict | None:
    if not os.path.exists(METRICS_FILE):
        return None
    with open(METRICS_FILE) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def get_model():
    """Return the trained model, reloading it if the .pkl changed on disk."""
    if not os.path.exists(MODEL_FILE):
        return None
    mtime = os.path.getmtime(MODEL_FILE)
    if _cache["model"] is None or _cache["mtime"] != mtime:
        _cache["model"] = joblib.load(MODEL_FILE)
        _cache["mtime"] = mtime
    return _cache["model"]


def predict(features: np.ndarray) -> dict | None:
    """Predict one feature vector. Returns {label, confidence, probabilities}."""
    model = get_model()
    if model is None:
        return None
    probabilities = model.predict_proba(features.reshape(1, -1))[0]
    best = int(np.argmax(probabilities))
    return {
        "label": str(model.classes_[best]),
        "confidence": round(float(probabilities[best]), 4),
        "probabilities": {
            str(c): round(float(p), 4)
            for c, p in zip(model.classes_, probabilities)
        },
    }
