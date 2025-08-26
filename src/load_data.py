import pandas as pd
from .config import DATA_RAW
from .logger import get_logger

logger = get_logger(__name__)

def load_data() -> pd.DataFrame:
    logger.info(f"Loading dataset from {DATA_RAW}")
    df = pd.read_csv(DATA_RAW)
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"dtypes:\n{df.dtypes}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")
    return df

if __name__ == "__main__":
    _ = load_data()
