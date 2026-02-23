# Project 2 — Disaster Preparedness (Floods/Landslides), Sri Lanka

ML pipeline to predict **weather-derived high flood-risk days** (extreme precipitation next day) for early warning and preparedness. Uses **Open-Meteo historical weather only**; does not predict actual flood or landslide occurrence (that would require event records).

## Data & narrative

- **Locations:** Colombo (flood-prone), Kandy (Central Highlands, landslide risk), Batticaloa (eastern coast).
- **Source:** [Open-Meteo Archive API](https://open-meteo.com/en/docs/historical-weather-api) — daily temperature, precipitation, wind (2020–2024).
- **Target:** `high_flood_risk_tomorrow` = 1 if next-day precipitation > 50 mm (binary classification).
- **Features:** Precipitation (daily, rolling 1/3/7-day), Antecedent Precipitation Index (API), heavy_rain_day, temperature, wind_speed_10m_max, location_id.

## Setup

```bash
cd project2
pip install -r requirements.txt
```

## Pipeline (run from `project2/`)

1. **Fetch data:** `python -m src.fetch_weather`
2. **Preprocess:** `python -m src.preprocess`
3. **Train:** `python -m src.train`
4. **Evaluate:** `python -m src.evaluate`
5. **Explain (SHAP):** `python -m src.explain`

## Optional

- **Notebooks:** `notebooks/01_eda.ipynb`, `notebooks/02_preprocessing.ipynb` (run with project root = `project2`).
- **Frontend:** `streamlit run frontend/app.py`

## Outputs

- `data/raw/weather_raw.csv` — raw API data
- `data/processed/` — train/val/test splits, feature_columns.txt
- `models/model.pkl` — trained XGBoost classifier
- `outputs/figures/` — confusion matrix, ROC curve, SHAP plots
- `outputs/metrics.json` — test metrics
