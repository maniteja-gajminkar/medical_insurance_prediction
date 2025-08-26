"""
evaluate.py
------------
This script loads the trained model from .joblib
and evaluates it on a fresh test split.
"""

import json
import pandas as pd
import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from .config import DATA_RAW, NUM_COLS, CAT_COLS, TARGET, PIPELINE_PATH, METRICS_PATH
from .logger import get_logger

logger = get_logger(__name__)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate():
    # 1) Check if model exists
    if not Path(PIPELINE_PATH).exists():
        raise FileNotFoundError("⚠️ Train first! No saved pipeline found.")

    # 2) Load dataset again
    df = pd.read_csv(DATA_RAW)
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET]

    # 3) Create a new train/test split (80/20)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    # 4) Load trained pipeline from joblib
    pipe = joblib.load(PIPELINE_PATH)
    logger.info(f"✅ Loaded pipeline from {PIPELINE_PATH}")

    # 5) Predict on test data
    preds = pipe.predict(X_test)

    # 6) Calculate metrics
    metrics = {
        "rmse": float(rmse(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }

    # 7) Save metrics to JSON file
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"📊 Saved metrics to {METRICS_PATH}")
    logger.info(metrics)

if __name__ == "__main__":
    evaluate()
