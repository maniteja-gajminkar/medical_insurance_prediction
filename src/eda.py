from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .config import EDA_DIR, DATA_RAW
from .logger import get_logger

logger = get_logger(__name__)

def run_eda(df: pd.DataFrame) -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    # Summary
    desc = df.describe(include="all")
    desc.to_csv(EDA_DIR / "describe.csv", index=True)
    logger.info("Saved describe.csv")

    # Distribution of charges
    plt.figure(figsize=(8,5))
    sns.histplot(df["charges"], bins=40, kde=True)
    plt.title("Distribution of Insurance Charges")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "charges_distribution.png")
    plt.close()

    # Boxplots
    plt.figure(figsize=(6,4))
    sns.boxplot(x="smoker", y="charges", data=df)
    plt.title("Charges vs Smoker")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "charges_by_smoker.png")
    plt.close()

    plt.figure(figsize=(8,4))
    sns.boxplot(x="region", y="charges", data=df)
    plt.title("Charges vs Region")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "charges_by_region.png")
    plt.close()

    # Numeric scatterplots
    for col in ["age", "bmi", "children"]:
        plt.figure(figsize=(6,4))
        sns.scatterplot(x=col, y="charges", data=df, alpha=0.6)
        plt.title(f"Charges vs {col.capitalize()}")
        plt.tight_layout()
        plt.savefig(EDA_DIR / f"charges_vs_{col}.png")
        plt.close()

def main():
    df = pd.read_csv(DATA_RAW)
    run_eda(df)
    logger.info(f"EDA artifacts saved to {EDA_DIR}")

if __name__ == "__main__":
    main()
