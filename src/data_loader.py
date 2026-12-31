"""Data loading and cleaning utilities for the Indian House Price dataset."""

from pathlib import Path
import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/riyasingla121/"
    "house-price-prediction-eda/main/Indian_House_Price_Dataset.csv"
)
LOCAL_DATA_PATH = Path(__file__).resolve().parent.parent / "Indian_House_Price_Dataset.csv"
TARGET = "Price"


def load_raw_data(path: str | Path = LOCAL_DATA_PATH) -> pd.DataFrame:
    """Load the dataset from a local CSV if available; otherwise download it."""
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    df = pd.read_csv(DATA_URL)
    try:
        df.to_csv(path, index=False)
    except OSError:
        pass
    return df


def clean_data(df: pd.DataFrame, target_col: str = TARGET) -> tuple[pd.DataFrame, dict]:
    """Remove duplicates, drop invalid targets, and impute missing feature values."""
    report = {
        "initial_rows": int(len(df)),
        "duplicates_removed": int(df.duplicated().sum()),
        "missing_before": int(df.isna().sum().sum()),
    }

    cleaned = df.drop_duplicates().copy()

    if "Property_ID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Property_ID"])

    if target_col not in cleaned.columns:
        raise ValueError(f"Expected '{target_col}' column. Found: {list(cleaned.columns)}")

    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[target_col])
    cleaned = cleaned[cleaned[target_col] > 0]

    numeric_cols = cleaned.select_dtypes(include="number").columns.drop(target_col, errors="ignore")
    cat_cols = cleaned.select_dtypes(exclude="number").columns

    for col in numeric_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in cat_cols:
        if cleaned[col].isna().any():
            mode_val = cleaned[col].mode()
            cleaned[col] = cleaned[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

    report["final_rows"] = int(len(cleaned))
    report["missing_after"] = int(cleaned.isna().sum().sum())
    return cleaned, report
