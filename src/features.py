from typing import List, Tuple

import numpy as np
import pandas as pd


def add_rolling_precip_features(
    df: pd.DataFrame,
    window_days_list: List[int] = [1, 3, 7],
    precip_col: str = "precip_mm",
) -> pd.DataFrame:
    """
    Add rolling precipitation sums per grid cell.
    """
    df = df.sort_values(["lat", "lon", "time"]).copy()

    for window in window_days_list:
        feat_name = f"rolling_{window}d_precip"
        df[feat_name] = (
            df.groupby(["lat", "lon"])[precip_col]
            .rolling(window=window, min_periods=1)
            .sum()
            .reset_index(level=[0, 1], drop=True)
        )

    return df


def add_anomaly_features(
    df: pd.DataFrame,
    anomaly_col: str = "precip_anom",
) -> pd.DataFrame:
    """
    Ensure anomaly column exists and can be extended later.
    """
    if anomaly_col not in df.columns:
        df[anomaly_col] = np.nan
    return df


def prepare_model_matrix(
    df: pd.DataFrame,
    target_col: str = "flood_label",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix X and label vector y.
    """
    feature_cols = [
        "precip_mm",
        "rolling_1d_precip",
        "rolling_3d_precip",
        "rolling_7d_precip",
        "precip_anom",
        "elevation_m",
        "lat",
        "lon",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df[target_col].astype(int)
    return X, y
