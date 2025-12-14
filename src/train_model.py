from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

from .config import MERGED_DATA_PATH, MODELS_DIR, TARGET_COLUMN
from .features import prepare_model_matrix

def train_baseline_models():
    if not MERGED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Merged data not found at {MERGED_DATA_PATH}. "
            "Create it first (see README / src.data_loading)."
        )

    df = pd.read_csv(MERGED_DATA_PATH, parse_dates=["time"])
    X, y = prepare_model_matrix(df, target_col=TARGET_COLUMN)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logreg = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced",
    )
    logreg.fit(X_train, y_train)
    logreg_proba = logreg.predict_proba(X_test)[:, 1]
    logreg_auc = roc_auc_score(y_test, logreg_proba)
    print("Logistic Regression ROC-AUC:", logreg_auc)
    print("Logistic Regression Report:")
    print(classification_report(y_test, logreg.predict(X_test)))
    joblib.dump(logreg, MODELS_DIR / "baseline_logreg.joblib")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_proba)
    print("Random Forest ROC-AUC:", rf_auc)
    print("Random Forest Report:")
    print(classification_report(y_test, rf.predict(X_test)))
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib")

if __name__ == "__main__":
    train_baseline_models()
