from pathlib import Path

# ----- Paths -----
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "medical_insurance.csv"
REPORTS = ROOT / "reports"
EDA_DIR = REPORTS / "eda"
MODELS_DIR = ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "insurance_pipeline.joblib"
METRICS_PATH = REPORTS / "metrics.json"

# ----- Columns -----
TARGET = "charges"
NUM_COLS = ["age", "bmi", "children"]
CAT_COLS = ["sex", "smoker", "region"]
