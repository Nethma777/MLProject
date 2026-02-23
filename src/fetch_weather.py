"""
Fetch historical weather from Open-Meteo archive API for Sri Lankan flood-prone areas.
Saves raw daily data to data/raw/weather_raw.csv.
Used for disaster preparedness: weather-derived flood/landslide risk (not actual event records).
"""
import requests
import pandas as pd
from pathlib import Path

from src.config import RAW_DIR

# Sri Lanka: flood-prone areas — Colombo, Central Highlands, Eastern coast
LOCATIONS = [
    {"name": "Colombo", "lat": 6.9271, "lon": 79.8612},       # Western, flood-prone
    {"name": "Kandy", "lat": 7.2931, "lon": 80.6333},        # Central Highlands (landslide risk)
    {"name": "Batticaloa", "lat": 7.7167, "lon": 81.7000},   # Eastern coast (cyclone/flood)
]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# 4 years of daily data for enough rows (3 locations × ~1460 days)
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"


def fetch_location(lat: float, lon: float, start: str, end: str) -> dict:
    """Request daily weather for one location. Returns API response as dict."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Colombo",
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    rows = []
    for loc in LOCATIONS:
        data = fetch_location(loc["lat"], loc["lon"], START_DATE, END_DATE)
        daily = data.get("daily", {})
        times = daily.get("time", [])
        n = len(times)
        for i in range(n):
            rows.append({
                "date": times[i],
                "location": loc["name"],
                "latitude": loc["lat"],
                "longitude": loc["lon"],
                "temperature_2m_max": daily.get("temperature_2m_max", [None] * n)[i],
                "temperature_2m_min": daily.get("temperature_2m_min", [None] * n)[i],
                "precipitation_sum": daily.get("precipitation_sum", [None] * n)[i],
                "wind_speed_10m_max": daily.get("wind_speed_10m_max", [None] * n)[i],
            })
    df = pd.DataFrame(rows)
    out = RAW_DIR / "weather_raw.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    return df


if __name__ == "__main__":
    main()
