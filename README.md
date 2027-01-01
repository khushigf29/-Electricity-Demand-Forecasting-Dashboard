# Electricity Demand Forecasting Dashboard

A Streamlit dashboard for exploring electricity demand and short-term forecasts alongside weather data.

## Features

- Hourly demand forecasts for a selected region
- Simulated demand for Bengaluru, Delhi, and Chennai, based on live weather
- EIA demand data for supported US regions (requires an API key)
- Weather history and forecast from Open-Meteo
- Demand heatmap, load profile, load duration curve, and forecast charts
- Forecast accuracy metrics and downloadable forecast CSV

## Requirements

- Python 3.11
- Internet access for weather data and, for US regions, EIA demand data

## Install and run

From the project directory, run:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m streamlit run app.py
```

Then open the local URL printed by Streamlit, usually `http://localhost:8501`.

## EIA API key

Indian city selections use simulated demand and do not require a key. For a US region, enter an EIA API key in the sidebar. You can request a key from [EIA Open Data](https://www.eia.gov/opendata/).

## Data sources

- Weather: [Open-Meteo](https://open-meteo.com/)
- US electricity demand: [U.S. Energy Information Administration API](https://www.eia.gov/opendata/)
