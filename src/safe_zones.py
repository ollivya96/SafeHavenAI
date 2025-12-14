from typing import Optional

import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    """
    Compute Haversine distance between two points (in kilometers).
    """
    R = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def recommend_safe_zones(
    current_lat: float,
    current_lon: float,
    df: pd.DataFrame,
    risk_column: str = "predicted_risk",
    elevation_col: str = "elevation_m",
    min_elevation_gain: float = 5.0,
    max_radius_km: float = 50.0,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Recommend safer nearby grid cells based on:
        - Lower predicted risk than current location.
        - Higher elevation by at least `min_elevation_gain`.
        - Within `max_radius_km` distance.
    """
    if risk_column not in df.columns:
        raise ValueError(f"{risk_column} column not found in dataframe.")
    if elevation_col not in df.columns:
        raise ValueError(f"{elevation_col} column not found in dataframe.")

    # Estimate current risk/elevation from nearest point
    df = df.copy()
    df["distance_km"] = haversine_km(current_lat, current_lon, df["lat"], df["lon"])
    nearest = df.sort_values("distance_km").iloc[0]
    current_risk = nearest[risk_column]
    current_elev = nearest[elevation_col]

    # Filter safer candidates
    candidates = df[
        (df["distance_km"] <= max_radius_km)
        & (df[elevation_col] >= current_elev + min_elevation_gain)
        & (df[risk_column] < current_risk)
    ].copy()

    if candidates.empty:
        return candidates

    candidates = candidates.sort_values([risk_column, "distance_km"]).head(top_k)
    return candidates[["lat", "lon", "distance_km", risk_column, elevation_col]]
