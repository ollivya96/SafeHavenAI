from pathlib import Path
from typing import Optional

import pandas as pd
import geopandas as gpd

from .config import (
    GPM_DIR,
    CPC_DIR,
    EMDAT_DIR,
    ELEVATION_DIR,
    MERGED_DATA_PATH,
    REGION_BBOX,
    PROCESSED_DIR,
)


def load_gpm_precip() -> pd.DataFrame:
    """
    Load GPM precipitation data for the study region.

    Expected schema:
        time (datetime), lat (float), lon (float), precip_mm (float)
    """
    csv_files = list(Path(GPM_DIR).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No GPM CSV files found in {GPM_DIR}")

    frames = []
    for f in csv_files:
        df = pd.read_csv(f, parse_dates=["time"])
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)

    mask = (
        (df_all["lat"] >= REGION_BBOX["min_lat"])
        & (df_all["lat"] <= REGION_BBOX["max_lat"])
        & (df_all["lon"] >= REGION_BBOX["min_lon"])
        & (df_all["lon"] <= REGION_BBOX["max_lon"])
    )
    return df_all.loc[mask].reset_index(drop=True)


def load_cpc_anomalies() -> pd.DataFrame:
    """
    Load CPC rainfall anomalies.

    Expected schema:
        time (datetime), lat, lon, precip_anom (float)
    """
    csv_files = list(Path(CPC_DIR).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CPC CSV files found in {CPC_DIR}")

    frames = []
    for f in csv_files:
        df = pd.read_csv(f, parse_dates=["time"])
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)

    mask = (
        (df_all["lat"] >= REGION_BBOX["min_lat"])
        & (df_all["lat"] <= REGION_BBOX["max_lat"])
        & (df_all["lon"] >= REGION_BBOX["min_lon"])
        & (df_all["lon"] <= REGION_BBOX["max_lon"])
    )
    return df_all.loc[mask].reset_index(drop=True)


def load_emdat_flood_events() -> pd.DataFrame:
    """
    Load EM-DAT flood events.

    Expected preprocessed schema:
        time (datetime), lat (float), lon (float), flood_label (0/1)
    """
    csv_files = list(Path(EMDAT_DIR).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No EM-DAT CSV files found in {EMDAT_DIR}")

    # Assume one preprocessed EM-DAT file
    df = pd.read_csv(csv_files[0], parse_dates=["time"])
    return df


def load_elevation() -> gpd.GeoDataFrame:
    """
    Load elevation data.

    Expected schema:
        lat (float), lon (float), elevation_m (float)
    """
    csv_files = list(Path(ELEVATION_DIR).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No elevation CSV files found in {ELEVATION_DIR}")

    df = pd.read_csv(csv_files[0])
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    return gdf


def merge_datasets(
    gpm_df: pd.DataFrame,
    cpc_df: pd.DataFrame,
    emdat_df: pd.DataFrame,
    elevation_gdf: Optional[gpd.GeoDataFrame] = None,
    time_freq: str = "D",
) -> pd.DataFrame:
    """
    Merge GPM, CPC, EM-DAT, and elevation into a single modeling dataset.
    """
    gpm_df = gpm_df.copy()
    cpc_df = cpc_df.copy()
    emdat_df = emdat_df.copy()

    gpm_df["time"] = gpm_df["time"].dt.to_period(time_freq).dt.to_timestamp()
    cpc_df["time"] = cpc_df["time"].dt.to_period(time_freq).dt.to_timestamp()
    emdat_df["time"] = emdat_df["time"].dt.to_period(time_freq).dt.to_timestamp()

    # Merge GPM and CPC
    merged = pd.merge(
        gpm_df,
        cpc_df,
        on=["time", "lat", "lon"],
        how="left",
        suffixes=("_gpm", "_cpc"),
    )

    # Merge EM-DAT labels
    merged = pd.merge(
        merged,
        emdat_df[["time", "lat", "lon", "flood_label"]],
        on=["time", "lat", "lon"],
        how="left",
    )
    merged["flood_label"] = merged["flood_label"].fillna(0).astype(int)

    # Add elevation
    if elevation_gdf is not None:
        elev_df = elevation_gdf.copy()
        elev_df["lon"] = elev_df.geometry.x
        elev_df["lat"] = elev_df.geometry.y
        elev_df = elev_df.drop(columns="geometry")

        merged = pd.merge(
            merged,
            elev_df[["lat", "lon", "elevation_m"]],
            on=["lat", "lon"],
            how="left",
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(MERGED_DATA_PATH, index=False)
    return merged
