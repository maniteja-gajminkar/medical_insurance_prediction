"""
train.py
---------
This script trains a Random Forest model on the medical insurance dataset
and saves the trained pipeline as a .joblib file.
"""

import pandas as pd
import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import DATA_RAW, NUM_COLS, CAT_COLS, TARGET, PIPELINE_PATH, MODELS_DIR
from .preprocess import make_preprocessor
from .logger import get_logger

logger = get_logger(__name__)

# helper function for RMSE


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def train():
    # 1) Load dataset
    df = pd.read_csv(DATA_RAW)
    X = df[NUM_COLS + CAT_COLS]   # input features
    y = df[TARGET]                # target (charges)

    # 2) Split into training and validation sets (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3) Preprocessor (scale numbers, encode categories)
    pre = make_preprocessor()

    # 4) Model (Random Forest)
    model = RandomForestRegressor(
        n_estimators=300,   # number of trees
        random_state=42
    )

    # 5) Create pipeline = preprocessing + model
    pipe = Pipeline(steps=[("pre", pre), ("model", model)])

    # 6) Train (fit) the pipeline
    pipe.fit(X_train, y_train)

    # 7) Evaluate on validation data
    preds = pipe.predict(X_val)
    logger.info(f"RMSE: {rmse(y_val, preds):.2f}")
    logger.info(f"MAE: {mean_absolute_error(y_val, preds):.2f}")

    # 8) Save trained pipeline to joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, PIPELINE_PATH, compress=3)
    logger.info(f"✅ Saved pipeline to {PIPELINE_PATH}")

if __name__ == "__main__":
    train()
