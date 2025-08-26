from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import NUM_COLS, CAT_COLS

def make_preprocessor() -> ColumnTransformer:
    """
    Scales numeric columns and one-hot encodes categorical columns.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
