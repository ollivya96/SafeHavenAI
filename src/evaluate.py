from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report

from .config import MERGED_DATA_PATH, MODELS_DIR, TARGET_COLUMN
from .features import prepare_model_matrix

def evaluate_model(model_path: Path):
    if not MERGED_DATA_PATH.exists():
        raise FileNotFoundError(f"Merged data not found at {MERGED_DATA_PATH}.")

    df = pd.read_csv(MERGED_DATA_PATH, parse_dates=["time"])
    X, y = prepare_model_matrix(df, target_col=TARGET_COLUMN)

    model = joblib.load(model_path)
    proba = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, proba)
    print(f"Model: {model_path.name}")
    print("ROC-AUC:", auc)
    print("Classification Report:")
    print(classification_report(y, model.predict(X)))

if __name__ == "__main__":
    rf_path = MODELS_DIR / "random_forest.joblib"
    if rf_path.exists():
        evaluate_model(rf_path)
    else:
        print(f"No model found at {rf_path}")
