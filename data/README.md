# Dataset — Disaster Preparedness (Floods/Landslides), Sri Lanka

## Problem & relevance

**Improving disaster preparedness for floods and landslides.** Sri Lanka faces heavy rainfall, cyclones, and landslides (e.g. Central Highlands, eastern coast, Colombo). Using historical weather only, we build a model to **predict weather-derived high flood-risk days** (extreme precipitation next day) to support early warning, evacuation, and preparedness. We do **not** predict actual flood or landslide occurrence—that would require a separate event database.

## Data source

- **Source:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (`archive-api.open-meteo.com/v1/archive`).
- **How collected:** Script `src/fetch_weather.py` requests daily temperature, precipitation, and wind for three Sri Lankan flood-prone areas (Colombo, Kandy, Batticaloa), 2020–2024.
- **Ethics:** Public, non-personal reanalysis data; no API key required.

## Schema

- **Features (numeric):** `location_id`, `temperature_2m_max`, `temperature_2m_min`, `temperature_mean`, `precipitation_sum`, `precipitation_rolling_1d`, `precipitation_rolling_3d`, `precipitation_rolling_7d`, `antecedent_precip_index`, `heavy_rain_day`, `wind_speed_10m_max`.
- **Target:** `high_flood_risk_tomorrow` (binary: 1 if next-day precipitation > 50 mm, else 0).
- **Size:** ~4,000+ rows (3 locations × ~1,460 days, minus missing/last-day drop).

## Preprocessing

- **Cleaning:** Drop rows with missing or infinite values in features and target.
- **Encoding:** `location` → `location_id` (integer).
- **Derived:** Rolling 1/3/7-day precipitation; Antecedent Precipitation Index (API) with decay 0.9 over 7 days; `heavy_rain_day` (1 if precip > 50 mm).
- **Split:** Time-based 70% train / 15% val / 15% test (no future leakage).

## Folder usage

- **raw/** — `weather_raw.csv` (date, location, lat, lon, temperature_2m_max/min, precipitation_sum, wind_speed_10m_max).
- **processed/** — `weather_processed.csv`, `train.csv`, `val.csv`, `test.csv`, `feature_columns.txt`.
