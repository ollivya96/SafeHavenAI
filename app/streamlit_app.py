import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import MERGED_DATA_PATH, MODELS_DIR
from src.features import prepare_model_matrix
from src.safe_zones import recommend_safe_zones


# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(page_title="SafeHavenAI", layout="wide")

# Minimal styling for nicer “button” feel
st.markdown(
    """
    <style>
    .navbtn > button {
        width: 100%;
        padding: 0.8rem 1rem;
        border-radius: 12px;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .card {
        border: 1px solid #e6e6e6;
        border-radius: 16px;
        padding: 16px;
        background: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# Load data & model
# ----------------------------
if not MERGED_DATA_PATH.exists():
    st.error(
        f"Merged dataset not found at {MERGED_DATA_PATH}.\n\n"
        "If you’re using the synthetic repo, it should exist. If not, re-download the repo zip."
    )
    st.stop()

df = pd.read_csv(MERGED_DATA_PATH, parse_dates=["time"])

model_path = MODELS_DIR / "random_forest.joblib"
if not model_path.exists():
    st.error(
        f"Model checkpoint not found at {model_path}.\n\n"
        "Run: `py -m pip install -r requirements.txt` then `py -m src.train_model` (or `python -m src.train_model`)."
    )
    st.stop()

model = joblib.load(model_path)

X, y = prepare_model_matrix(df)
df = df.copy()
df["predicted_risk"] = model.predict_proba(X)[:, 1]


# ----------------------------
# Helpers
# ----------------------------
def risk_bucket(p: float):
    if p >= 0.67:
        return "High", "🔴", "red"
    if p >= 0.33:
        return "Moderate", "🟠", "orange"
    return "Low", "🟢", "green"


def nearest_point(lat, lon):
    # quick nearest neighbor in lat/lon space
    dd = ((df["lat"] - lat) ** 2 + (df["lon"] - lon) ** 2) ** 0.5
    return df.iloc[dd.idxmin()]


# ----------------------------
# Navigation using buttons
# ----------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"

st.sidebar.title("SafeHavenAI")
st.sidebar.caption("Navigate sections")

def nav_button(label, target):
    clicked = st.sidebar.markdown('<div class="navbtn">', unsafe_allow_html=True)
    if st.sidebar.button(label):
        st.session_state.page = target
    st.sidebar.markdown("</div>", unsafe_allow_html=True)

nav_button("🏠 Home", "Home")
nav_button("📍 Check Risk", "Check Risk")
nav_button("🧭 Safe Zones", "Safe Zones")
nav_button("📊 Data & Trends", "Data & Trends")
nav_button("ℹ️ About", "About")

st.sidebar.divider()

# Shared inputs (kept in sidebar so user doesn’t redo them)
st.sidebar.subheader("Location")
lat = st.sidebar.slider(
    "Latitude",
    float(df["lat"].min()),
    float(df["lat"].max()),
    float(df["lat"].mean()),
)
lon = st.sidebar.slider(
    "Longitude",
    float(df["lon"].min()),
    float(df["lon"].max()),
    float(df["lon"].mean()),
)

near = nearest_point(lat, lon)
p = float(near["predicted_risk"])
bucket, emoji, color = risk_bucket(p)


# ----------------------------
# Pages
# ----------------------------
page = st.session_state.page

if page == "Home":
    st.title("SafeHavenAI")
    st.write("A flood-risk predictor + safe-zone recommender (demo with synthetic data).")

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected Risk", f"{bucket} {emoji}", f"{p:.2f}")
    if "elevation_m" in df.columns and pd.notna(near.get("elevation_m")):
        c2.metric("Elevation (nearest cell)", f"{float(near['elevation_m']):.1f} m")
    else:
        c2.metric("Elevation", "N/A")
    c3.metric("Nearest Grid Point", f"({near['lat']:.3f}, {near['lon']:.3f})")

    st.markdown(
        f"""
        <div class="card">
        <h3 style="margin-top:0;">What this app does</h3>
        <ul>
          <li><b>Check Risk</b>: estimates flood risk probability for your selected location.</li>
          <li><b>Safe Zones</b>: suggests nearby locations that are higher elevation and lower risk.</li>
          <li><b>Data & Trends</b>: shows rainfall and risk patterns over time.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.subheader("Quick Map")
    st.map(df[["lat", "lon"]])

elif page == "Check Risk":
    st.title("📍 Check Flood Risk")

    st.markdown(
        f"""
        <div class="card">
          <h3 style="margin-top:0;">Risk Summary</h3>
          <p style="font-size:18px;">
            <b>Risk Level:</b> <span style="color:{color}; font-weight:700;">{bucket}</span> {emoji}<br/>
            <b>Risk Probability:</b> {p:.2f}<br/>
            <b>Nearest grid cell:</b> ({near['lat']:.3f}, {near['lon']:.3f})
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.subheader("Location Map")
    st.map(pd.DataFrame([{"lat": float(near["lat"]), "lon": float(near["lon"])}]))

    st.write("")
    st.subheader("What influences this risk?")
    cols = ["precip_mm", "rolling_1d_precip", "rolling_3d_precip", "rolling_7d_precip", "precip_anom", "elevation_m"]
    available = [c for c in cols if c in df.columns]
    st.dataframe(near[available].to_frame("Value"))

elif page == "Safe Zones":
    st.title("🧭 Safe Zone Suggestions")

    st.write(
        "We search nearby grid points and recommend locations that are **higher elevation** and **lower predicted risk**."
    )

    safe_df = recommend_safe_zones(
        current_lat=float(near["lat"]),
        current_lon=float(near["lon"]),
        df=df,
        risk_column="predicted_risk",
        elevation_col="elevation_m",
        min_elevation_gain=10.0,
        max_radius_km=50.0,
        top_k=5,
    )

    if safe_df.empty:
        st.warning("No safe zones found with the current thresholds. Try adjusting location.")
    else:
        st.subheader("Top Recommendations")
        st.dataframe(
            safe_df.rename(
                columns={
                    "lat": "Latitude",
                    "lon": "Longitude",
                    "distance_km": "Distance (km)",
                    "predicted_risk": "Predicted Risk",
                    "elevation_m": "Elevation (m)",
                }
            )
        )

        st.subheader("Map of Recommendations")
        st.map(safe_df.rename(columns={"Latitude": "lat", "Longitude": "lon"})[["lat", "lon"]])

elif page == "Data & Trends":
    st.title("📊 Data & Trends")

    st.write("This section helps you explain your model behavior using data trends.")

    # Show risk distribution
    st.subheader("Risk Score Distribution")
    st.bar_chart(df["predicted_risk"])

    # Time trend around the nearest location
    st.subheader("Time Trend at Nearest Grid Cell")
    cell = df[(df["lat"] == near["lat"]) & (df["lon"] == near["lon"])].sort_values("time")

    if "precip_mm" in cell.columns:
        st.line_chart(cell.set_index("time")[["precip_mm"]])

    if "rolling_7d_precip" in cell.columns:
        st.line_chart(cell.set_index("time")[["rolling_7d_precip"]])

    st.subheader("Predicted Risk Over Time (Nearest Cell)")
    st.line_chart(cell.set_index("time")[["predicted_risk"]])

elif page == "About":
    st.title("ℹ️ About SafeHavenAI")

    st.markdown(
        """
        <div class="card">
        <h3 style="margin-top:0;">Project summary</h3>
        <p>
        SafeHavenAI is a capstone prototype that combines precipitation signals, anomaly context,
        and elevation to estimate flood risk and recommend safer nearby locations.
        </p>
        <h3>Important note</h3>
        <p>
        This demo uses synthetic data and does not replace official forecasts.
        Always follow local emergency guidance.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
