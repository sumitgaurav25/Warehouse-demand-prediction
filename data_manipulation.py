"""
Data manipulation and preprocessing for warehouse demand prediction.
Includes cleaning, feature engineering, and time-aware train/test split.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "warehouse_demand_raw.csv"

# Feature columns used by the model (excluding target and identifiers)
NUMERIC_FEATURES = [
    "day_of_week",
    "month",
    "year",
    "is_weekend",
    "demand_lag_1",
    "demand_lag_7",
    "demand_rolling_mean_7",
    "demand_rolling_std_7",
    "movement_type_encoded",
]
TARGET = "quantity_demanded"


def load_raw_data(csv_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load raw warehouse demand CSV."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    if df.isna().any().any():
        # Fill numeric with median per product
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isna().any():
                df[col] = df.groupby("product_id")[col].transform(lambda x: x.fillna(x.median()))
        df = df.dropna(subset=[TARGET])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate date-product rows, keeping first."""
    key = ["date", "product_id"]
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first")
    if len(df) < before:
        print(f"Removed {before - len(df)} duplicate rows.")
    return df


def clip_outliers(df: pd.DataFrame, target: str = TARGET, percentile_hi: float = 99, percentile_lo: float = 1) -> pd.DataFrame:
    """Clip extreme values per product to reduce outlier impact (optional)."""
    out = df.copy()
    for pid in out["product_id"].unique():
        mask = out["product_id"] == pid
        lo = np.percentile(out.loc[mask, target], percentile_lo)
        hi = np.percentile(out.loc[mask, target], percentile_hi)
        clipped = out.loc[mask, target].clip(lo, hi)
        out.loc[mask, target] = clipped.astype(np.int64)
    return out


def add_lag_and_rolling_features(df: pd.DataFrame, lags: list = None, window: int = 7) -> pd.DataFrame:
    """Add lag and rolling-window features per product (time-ordered)."""
    if lags is None:
        lags = [1, 7]
    out = df.sort_values(["product_id", "date"]).copy()
    for lag in lags:
        out[f"demand_lag_{lag}"] = out.groupby("product_id")[TARGET].shift(lag)
    out["demand_rolling_mean_7"] = out.groupby("product_id")[TARGET].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    out["demand_rolling_std_7"] = out.groupby("product_id")[TARGET].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).std()
    )
    out["demand_rolling_std_7"] = out["demand_rolling_std_7"].fillna(0)
    return out


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Encode movement_type: fast_moving=1, slow_moving=0."""
    out = df.copy()
    out["movement_type_encoded"] = (out["movement_type"] == "fast_moving").astype(int)
    return out


def prepare_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all preprocessing and feature engineering."""
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = clip_outliers(df)
    df = add_lag_and_rolling_features(df)
    df = encode_categorical(df)
    return df


def time_based_split(
    df: pd.DataFrame,
    date_col: str = "date",
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train and test by time (no future leakage).
    Latest `test_ratio` of dates go to test.
    """
    dates = df[date_col].sort_values().unique()
    n_test = max(1, int(len(dates) * test_ratio))
    test_dates = set(dates[-n_test:])
    train_df = df[~df[date_col].isin(test_dates)].copy()
    test_df = df[df[date_col].isin(test_dates)].copy()
    return train_df, test_df


def get_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list = None,
    target_col: str = TARGET,
    drop_na: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract X and y for modeling; drop rows with NaN in features (e.g. after lag)."""
    if feature_cols is None:
        feature_cols = NUMERIC_FEATURES
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].to_numpy()
    y = df[target_col].to_numpy()
    if drop_na:
        mask = ~np.isnan(X).any(axis=1)
        X, y = X[mask], y[mask]
    return X, y


def run_full_pipeline(csv_path: Path = RAW_PATH, test_ratio: float = 0.2):
    """
    Load raw data, run all manipulation, return train/test DataFrames and feature names.
    """
    df = load_raw_data(csv_path)
    df = prepare_features_and_target(df)
    train_df, test_df = time_based_split(df, test_ratio=test_ratio)
    feature_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    X_train, y_train = get_feature_matrix(train_df, feature_cols)
    X_test, y_test = get_feature_matrix(test_df, feature_cols)
    return {
        "train_df": train_df,
        "test_df": test_df,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_cols,
    }


if __name__ == "__main__":
    result = run_full_pipeline()
    print("Train size:", result["X_train"].shape[0], "Test size:", result["X_test"].shape[0])
    print("Features:", result["feature_names"])
