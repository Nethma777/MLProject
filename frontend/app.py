"""
Streamlit front-end for high flood-risk tomorrow (disaster preparedness).
Run from project root: python -m streamlit run frontend/app.py
"""
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LOCATION_NAMES = {
    0: "Colombo (Western, flood-prone)",
    1: "Kandy (Central Highlands, landslide risk)",
    2: "Batticaloa (Eastern coast)",
}

# Suggested input set that typically yields high risk (~99%+ probability)
HIGH_RISK_EXAMPLE = {
    "location_id": 1,           # Kandy (Central Highlands)
    "temperature_2m_max": 28.7,
    "temperature_2m_min": 21.8,
    "temperature_mean": 25.25,
    "precipitation_sum": 4.0,
    "precipitation_rolling_1d": 4.0,
    "precipitation_rolling_3d": 14.0,
    "precipitation_rolling_7d": 73.0,
    "antecedent_precip_index": 50.0,
    "heavy_rain_day": 0,
    "wind_speed_10m_max": 6.5,
}

# Distinct UI: dark accent, warning-style theme for disaster preparedness
STYLE = """
<style>
    /* Banner */
    .risk-banner {
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 50%, #0277bd 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        font-size: 0.95rem;
    }
    .risk-banner strong { color: #ffeb3b; }
    /* Input card */
    .input-card {
        background: #f5f5f5;
        border-left: 4px solid #1565c0;
        padding: 1rem 1.25rem;
        border-radius: 6px;
        margin: 0.75rem 0;
    }
    /* Result box */
    .result-high { background: #ffebee; border-left: 4px solid #c62828; padding: 1rem; border-radius: 6px; }
    .result-low  { background: #e8f5e9; border-left: 4px solid #2e7d32; padding: 1rem; border-radius: 6px; }
    /* Gauge label */
    .gauge-label { font-size: 0.85rem; color: #555; margin-top: 0.25rem; }
</style>
"""


@st.cache_resource
def load_model():
    model_path = PROJECT_ROOT / "models" / "model.pkl"
    if not model_path.exists():
        return None, None
    model = joblib.load(model_path)
    fc_path = PROJECT_ROOT / "models" / "feature_columns.pkl"
    feature_cols = joblib.load(fc_path) if fc_path.exists() else []
    return model, feature_cols


def main():
    st.set_page_config(
        page_title="Flood Risk Early Warning",
        page_icon="⚠️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(STYLE, unsafe_allow_html=True)

    # Header: distinct from project1 (no emoji title, banner instead)
    st.markdown(
        """
        <div class="risk-banner">
            <strong>⚠️ Disaster Preparedness — Early Warning</strong><br>
            Weather-derived flood/landslide risk for Sri Lanka (Colombo, Kandy, Batticaloa).
            Not a prediction of actual flood/landslide events. Data: Open-Meteo · Model: XGBoost.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("## Assess tomorrow’s flood risk")

    model, feature_cols = load_model()
    if model is None:
        st.error("Model not found. Train first: `python -m src.train` from project root.")
        return

    # Quick preset: run prediction with a known high-risk input set
    with st.expander("Quick try: high-risk preset", expanded=False):
        st.caption(
            "Preset from real data (Kandy, wet 7-day period, elevated API). "
            "Location: Kandy · Precip today: 4 mm · 3d: 14 mm · 7d: 73 mm · API: 50 · Wind: 6.5 km/h."
        )
        if st.button("Assess risk with this preset", key="preset_btn"):
            X = pd.DataFrame([HIGH_RISK_EXAMPLE])
            X = X[[c for c in feature_cols if c in X.columns]]
            proba = model.predict_proba(X)[0, 1]
            pred = 1 if proba >= 0.5 else 0
            st.metric("Risk score", f"{proba:.1%}")
            st.progress(float(proba))
            st.success("High risk" if pred == 1 else "Low risk")

    # Input mode: top radio (project1 uses sidebar)
    input_mode = st.radio(
        "How to provide inputs",
        ["Enter conditions manually", "Pick a row from the test set"],
        horizontal=True,
        key="mode",
    )
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    if not test_path.exists():
        test_path = PROCESSED_DIR / "test.csv"

    if input_mode == "Pick a row from the test set" and test_path.exists():
        test_df = pd.read_csv(test_path)
        row_idx = st.slider("Test set row index", 0, min(500, len(test_df) - 1), 0, key="sample_idx")
        sample = test_df.iloc[row_idx]
        st.caption(f"Date: {sample.get('date', '—')} · Location ID: {int(sample.get('location_id', 0))}")
        inputs = {c: float(sample[c]) for c in feature_cols if c in sample.index}
    else:
        # Manual: grouped in expanders (different from project1's flat 2-column)
        with st.expander("📍 Location", expanded=True):
            loc_id = st.selectbox(
                "Site",
                options=[0, 1, 2],
                format_func=lambda x: LOCATION_NAMES[x],
                index=0,
                key="loc",
            )
        with st.expander("🌧️ Precipitation & antecedent moisture", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                precip = st.number_input("Today (mm)", value=5.0, min_value=0.0, max_value=200.0, step=0.5, key="p")
                roll_1d = st.number_input("1-day sum (mm)", value=5.0, min_value=0.0, max_value=200.0, step=0.5, key="r1")
            with c2:
                roll_3d = st.number_input("3-day sum (mm)", value=10.0, min_value=0.0, max_value=400.0, step=1.0, key="r3")
                roll_7d = st.number_input("7-day sum (mm)", value=25.0, min_value=0.0, max_value=600.0, step=1.0, key="r7")
            with c3:
                api = st.number_input("Antecedent precip index", value=20.0, min_value=0.0, max_value=300.0, step=1.0, key="api")
                heavy_rain = st.radio("Heavy rain today (>50 mm)?", ["No", "Yes"], key="heavy")
        with st.expander("🌡️ Temperature & wind"):
            t1, t2, t3 = st.columns(3)
            with t1:
                temp_max = st.number_input("Max temp (°C)", value=30.0, min_value=15.0, max_value=45.0, step=0.5, key="tx")
                temp_min = st.number_input("Min temp (°C)", value=24.0, min_value=15.0, max_value=40.0, step=0.5, key="tn")
            with t2:
                wind = st.number_input("Wind 10m max (km/h)", value=15.0, min_value=0.0, max_value=100.0, step=0.5, key="wind")
            with t3:
                st.caption("Mean temp is computed from max/min.")
        temp_mean = (temp_max + temp_min) / 2
        heavy_val = 1 if heavy_rain == "Yes" else 0
        inputs = {
            "location_id": float(loc_id),
            "temperature_2m_max": temp_max,
            "temperature_2m_min": temp_min,
            "temperature_mean": temp_mean,
            "precipitation_sum": precip,
            "precipitation_rolling_1d": roll_1d,
            "precipitation_rolling_3d": roll_3d,
            "precipitation_rolling_7d": roll_7d,
            "antecedent_precip_index": api,
            "heavy_rain_day": float(heavy_val),
            "wind_speed_10m_max": wind,
        }

    # Single prominent button (different label)
    if st.button("Assess risk", type="primary", use_container_width=True):
        X = pd.DataFrame([inputs])
        X = X[[c for c in feature_cols if c in X.columns]]
        proba = model.predict_proba(X)[0, 1]
        pred = 1 if proba >= 0.5 else 0

        st.markdown("---")
        st.markdown("### Result")
        if pred == 1:
            st.markdown(
                '<div class="result-high"><strong>High risk</strong> — Tomorrow is predicted as a high flood-risk day (e.g. >50 mm precip). Consider early warning and preparedness.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-low"><strong>Low risk</strong> — Tomorrow is predicted below the extreme-precipitation threshold.</div>',
                unsafe_allow_html=True,
            )
        st.metric("Risk score (probability)", f"{proba:.1%}")
        st.progress(float(proba))
        st.caption("Threshold: 50 mm precipitation next day. Risk is weather-derived only.")

    with st.expander("About feature importance (SHAP)"):
        st.markdown("""
        - **Precipitation** (today, 1d/3d/7d sums), **antecedent precip index**, and **heavy_rain_day** drive risk.
        - **Wind** and **temperature** add secondary signal; **location** captures regional exposure.
        - See `outputs/figures/shap_summary.png` and `shap_importance.png` for full plots.
        """)


if __name__ == "__main__":
    main()
