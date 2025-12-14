from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

GPM_DIR = RAW_DIR / "gpm"
CPC_DIR = RAW_DIR / "cpc"
EMDAT_DIR = RAW_DIR / "emdat"
ELEVATION_DIR = RAW_DIR / "elevation"

# Processed dataset path (CSV for maximum portability)
MERGED_DATA_PATH = PROCESSED_DIR / "merged_flood_dataset.csv"

TARGET_COLUMN = "flood_label"

REGION_BBOX = {
    "min_lat": 30.0,
    "max_lat": 42.0,
    "min_lon": -85.0,
    "max_lon": -70.0,
}
