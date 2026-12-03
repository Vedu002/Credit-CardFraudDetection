"""Shared feature engineering and input validation for training and inference."""
from typing import List
import numpy as np
import pandas as pd

ENGINEERED_FEATURE_NAMES = ("Amount_log", "Time_sin", "Time_cos")
SECONDS_IN_DAY = 86400.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes robust transformed features: log-amount and cyclical time.

    Args:
        df: Input DataFrame containing raw transaction columns.

    Returns:
        Copy of df with engineered features appended where source columns exist.
    """
    df_out = df.copy()
    if "Amount" in df_out.columns:
        amounts = np.maximum(df_out["Amount"].astype("float64").values, 0.0)
        df_out["Amount_log"] = np.log1p(amounts).astype("float32")
    if "Time" in df_out.columns:
        time_cycle = (df_out["Time"].astype("float64").values % SECONDS_IN_DAY) / SECONDS_IN_DAY
        df_out["Time_sin"] = np.sin(2.0 * np.pi * time_cycle).astype("float32")
        df_out["Time_cos"] = np.cos(2.0 * np.pi * time_cycle).astype("float32")
    return df_out


def get_raw_feature_names(expected_features: List[str]) -> List[str]:
    """Returns raw input column names excluding derived engineered features."""
    return [f for f in expected_features if f not in ENGINEERED_FEATURE_NAMES]


def prepare_features_df(df_input: pd.DataFrame, expected_features: List[str]) -> pd.DataFrame:
    """Applies engineered features if expected by the model and validates finite values.

    Args:
        df_input: Raw or partially engineered DataFrame.
        expected_features: Ordered list of feature names expected by the scaler/model.

    Returns:
        Validated DataFrame ordered by expected_features with float32 dtype.

    Raises:
        ValueError: If required columns are missing or values contain NaN/Inf.
    """
    df_work = df_input
    needs_engineering = any(
        col in expected_features and col not in df_work.columns
        for col in ENGINEERED_FEATURE_NAMES
    )
    if needs_engineering:
        df_work = engineer_features(df_work)

    missing = [col for col in expected_features if col not in df_work.columns]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")

    X_df = df_work[expected_features].astype("float32")
    values = X_df.values
    if not np.all(np.isfinite(values)):
        raise ValueError("Input features contain NaN or infinite values.")
    return X_df
