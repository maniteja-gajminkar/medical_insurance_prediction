"""
predict_params.py (Beginner Friendly + Safe)
--------------------------------------------
Reads multiple test cases from params.yaml, normalizes categories,
runs predictions using the saved model, and saves results to reports/predictions_params.csv
"""

from pathlib import Path
import yaml
import pandas as pd
import joblib

from .config import PIPELINE_PATH, REPORTS

CATEGORICAL_COLS = ["sex", "smoker", "region"]

def _normalize_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure categories match training: strings, trimmed, lowercase.
       Also map booleans to 'yes'/'no' for smoker if they slip through."""
    df = df.copy()

    # map bools to 'yes'/'no' for smoker
    if "smoker" in df.columns:
        df["smoker"] = df["smoker"].replace({True: "yes", False: "no"})

    # force strings and lowercase for all categoricals
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    return df

def main():
    # 1) Ensure model exists
    if not Path(PIPELINE_PATH).exists():
        raise FileNotFoundError(f"Train first! Model not found: {PIPELINE_PATH}")

    # 2) Load pipeline
    pipe = joblib.load(PIPELINE_PATH)
    print(f"✅ Loaded model from {PIPELINE_PATH}")

    # 3) Load params.yaml
    params_path = Path(__file__).resolve().parents[1] / "params.yaml"
    if not params_path.exists():
        raise FileNotFoundError(f"No params.yaml found at {params_path}")

    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}

    scenarios = params.get("scenarios", [])
    if not scenarios:
        raise ValueError("params.yaml must contain a non-empty 'scenarios' list.")

    # 4) Build DataFrame and normalize categories
    X = pd.DataFrame(scenarios)
    X = _normalize_inputs(X)

    # 5) Predict
    preds = pipe.predict(X)
    X["predicted_charges"] = preds

    # 6) Save results
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS / "predictions_params.csv"
    X.to_csv(out_path, index=False)

    print(f"✅ Predictions saved to {out_path}")
    print(X)

if __name__ == "__main__":
    main()
