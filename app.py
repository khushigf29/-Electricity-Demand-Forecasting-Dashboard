"""Electricity Demand Forecasting – Live Dashboard
Run:  py -m pip install -r requirements.txt  &&  py -m streamlit run app.py
"""
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import GradientBoostingRegressor

st.set_page_config(page_title="Electricity Demand Forecast", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
.hero {padding: 18px 24px; border-radius: 16px; color: white; margin-bottom: 16px;
       background: linear-gradient(120deg,#0f2027,#203a43,#2c5364);}
.hero h1 {margin:0; font-size: 30px;} .hero p {margin:4px 0 0; opacity:.85; font-size:14px;}
.card {padding: 16px 18px; border-radius: 14px; color: white; height: 112px;
       box-shadow: 0 4px 12px rgba(0,0,0,.18);}
.card .t {font-size: 13px; opacity: .9;} .card .v {font-size: 28px; font-weight: 700; line-height: 1.25;}
.card .s {font-size: 12px; opacity: .9;}
.alert {padding: 12px 16px; border-radius: 10px; margin-bottom: 12px; font-weight: 500;}
</style>
""", unsafe_allow_html=True)

# name: (lat, lon, utc_offset_hours, EIA region or None, base MW for simulation)
LOCATIONS = {
    "Bengaluru, IN (simulated demand)": (12.97, 77.59, 5.5, None, 6500),
    "Delhi, IN (simulated demand)": (28.61, 77.21, 5.5, None, 7500),
    "Chennai, IN (simulated demand)": (13.08, 80.27, 5.5, None, 4500),
    "California, US (EIA real demand)": (34.05, -118.24, -8, "CISO", 28000),
    "Texas, US (EIA real demand)": (29.76, -95.37, -6, "ERCO", 50000),
    "New York, US (EIA real demand)": (40.71, -74.01, -5, "NYIS", 18000),
    "PJM, US (EIA real demand)": (41.88, -87.63, -6, "PJM", 100000),
}


# ---------------------------------------------------------------- data (APIs)
@st.cache_data(ttl=600, show_spinner="Fetching weather from Open-Meteo...")
def get_weather(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params=dict(latitude=lat, longitude=lon,
                    hourly="temperature_2m,relative_humidity_2m,wind_speed_10m",
                    past_days=21, forecast_days=4, timezone="UTC"),
        timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({"time": pd.to_datetime(h["time"]),
                         "temp": h["temperature_2m"],
                         "hum": h["relative_humidity_2m"],
                         "wind": h["wind_speed_10m"]})


@st.cache_data(ttl=600, show_spinner="Fetching demand from EIA...")
def get_eia(region, key):
    r = requests.get(
        "https://api.eia.gov/v2/electricity/rto/region-data/data/",
        params={"api_key": key, "frequency": "hourly", "data[0]": "value",
                "facets[respondent][]": region, "facets[type][]": "D",
                "sort[0][column]": "period", "sort[0][direction]": "desc",
                "length": 600},
        timeout=30)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["response"]["data"])
    d["time"] = pd.to_datetime(d["period"], format="%Y-%m-%dT%H")
    d["demand"] = pd.to_numeric(d["value"])
    return d[["time", "demand"]].sort_values("time")


def simulate_demand(df, base, off):
    """Weather-driven synthetic load (used where no open demand API exists)."""
    lh = ((df["time"].dt.hour + off) % 24).values
    dow = (df["time"] + pd.to_timedelta(off, unit="h")).dt.dayofweek.values
    daily = (0.10 * np.exp(-((lh - 10) ** 2) / 8) + 0.16 * np.exp(-((lh - 20) ** 2) / 8)
             - 0.12 * np.exp(-((lh - 3) ** 2) / 10))
    cooling = np.clip(df["temp"].values - 24, 0, None) * 0.025
    weekend = np.where(dow >= 5, -0.06, 0)
    noise = np.random.default_rng(42).normal(0, 0.012, len(df))
    return base * (1 + daily + cooling + weekend + noise)


# ---------------------------------------------------------------- model
FEATURES = ["hour_sin", "hour_cos", "dayofweek", "weekend", "temp", "humidity", "cooling_deg"]


def features(df, off):
    t = df["time"] + pd.to_timedelta(off, unit="h")
    h = t.dt.hour
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dayofweek": t.dt.dayofweek, "weekend": (t.dt.dayofweek >= 5).astype(int),
        "temp": df["temp"], "humidity": df["hum"],
        "cooling_deg": np.clip(df["temp"] - 24, 0, None)})


def train(df, off):
    m = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.08, random_state=0)
    m.fit(features(df, off), df["demand"])
    return m


def card(title, value, sub, color):
    return (f"<div class='card' style='background:linear-gradient(135deg,{color},{color}bb)'>"
            f"<div class='t'>{title}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚡ Controls")
loc = st.sidebar.selectbox("Region", list(LOCATIONS))
lat, lon, off, region, base = LOCATIONS[loc]
horizon = st.sidebar.slider("Forecast horizon (hours)", 24, 72, 48, 24)
key = st.sidebar.text_input("EIA API key (US regions only)", type="password") if region else ""
if st.sidebar.button("🔄 Refresh live data"):
    st.cache_data.clear()
st.sidebar.caption("Weather: Open-Meteo API · Demand: EIA API (real) or weather-driven simulation. "
                   "Data auto-refreshes every 10 minutes.")

# ---------------------------------------------------------------- pipeline
try:
    weather = get_weather(lat, lon)
except Exception as e:
    st.error(f"Weather API failed: {e}")
    st.stop()

now = pd.Timestamp.utcnow().tz_localize(None).floor("h")

if region:
    if not key:
        st.info("Enter your free EIA API key in the sidebar (eia.gov/opendata) to load real demand, "
                "or choose an Indian city to use simulated demand.")
        st.stop()
    try:
        dem = get_eia(region, key)
    except Exception as e:
        st.error(f"EIA API failed: {e}")
        st.stop()
    hist = dem.merge(weather, on="time", how="inner")
    source = f"EIA real demand ({region})"
else:
    hist = weather[weather["time"] <= now].copy()
    hist["demand"] = simulate_demand(hist, base, off)
    source = "Simulated from live weather"

hist = hist.dropna().reset_index(drop=True)
last = hist["time"].max()
future = weather[(weather["time"] > last) &
                 (weather["time"] <= last + pd.Timedelta(hours=horizon))].copy()

# backtest (last 24h) -> accuracy + uncertainty band
m_bt = train(hist.iloc[:-24], off)
test = hist.iloc[-24:]
bt = m_bt.predict(features(test, off))
resid = test["demand"].values - bt
mape = float(np.mean(np.abs(resid / test["demand"].values)) * 100)
rmse = float(np.sqrt(np.mean(resid ** 2)))

# final model + forecast
model = train(hist, off)
future["forecast"] = model.predict(features(future, off))
band = 1.96 * resid.std() * np.linspace(1.0, 1.6, len(future))
future["lo"], future["hi"] = future["forecast"] - band, future["forecast"] + band

for d in (hist, future):
    d["local"] = d["time"] + pd.to_timedelta(off, unit="h")
test = hist.iloc[-24:]
last_local = hist["local"].max()

next24 = future.iloc[:24]
peak = next24.loc[next24["forecast"].idxmax()]
low = next24.loc[next24["forecast"].idxmin()]
hist_max = hist["demand"].max()
util = peak["forecast"] / hist_max * 100
delta24 = (hist["demand"].iloc[-1] / hist["demand"].iloc[-25] - 1) * 100 if len(hist) > 25 else 0
energy_gwh = next24["forecast"].sum() / 1000

# ---------------------------------------------------------------- header + alert
st.markdown(f"""<div class='hero'><h1>⚡ Electricity Demand Forecasting Dashboard</h1>
<p>{loc} &nbsp;|&nbsp; Source: {source} &nbsp;|&nbsp; Last observation: {last_local:%d %b %Y, %H:%M} local time</p></div>""",
            unsafe_allow_html=True)

if util >= 95:
    st.markdown(f"<div class='alert' style='background:#fde2e2;color:#8a1c1c'>🔴 High demand alert: forecast peak "
                f"{peak['forecast']:,.0f} MW at {peak['local']:%a %H:%M} is {util:.0f}% of the recent maximum.</div>",
                unsafe_allow_html=True)
elif util >= 85:
    st.markdown(f"<div class='alert' style='background:#fff3cd;color:#7a5b00'>🟡 Elevated demand expected: peak "
                f"{peak['forecast']:,.0f} MW at {peak['local']:%a %H:%M} ({util:.0f}% of recent maximum).</div>",
                unsafe_allow_html=True)
else:
    st.markdown(f"<div class='alert' style='background:#dff5e3;color:#14532d'>🟢 Normal demand expected in the next 24 hours "
                f"(peak at {util:.0f}% of recent maximum).</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- KPI cards
r1 = st.columns(4)
r1[0].markdown(card("Current demand", f"{hist['demand'].iloc[-1]:,.0f} MW",
                    f"{delta24:+.1f}% vs 24h ago", "#1f77b4"), unsafe_allow_html=True)
r1[1].markdown(card("Forecast peak (24h)", f"{peak['forecast']:,.0f} MW",
                    f"at {peak['local']:%a %H:%M}", "#d62728"), unsafe_allow_html=True)
r1[2].markdown(card("Forecast minimum (24h)", f"{low['forecast']:,.0f} MW",
                    f"at {low['local']:%a %H:%M}", "#2ca02c"), unsafe_allow_html=True)
r1[3].markdown(card("Energy needed (24h)", f"{energy_gwh:,.1f} GWh",
                    f"avg {next24['forecast'].mean():,.0f} MW", "#9467bd"), unsafe_allow_html=True)
st.write("")
r2 = st.columns(4)
r2[0].markdown(card("Temperature now", f"{hist['temp'].iloc[-1]:.1f} °C",
                    f"humidity {hist['hum'].iloc[-1]:.0f}%", "#ff7f0e"), unsafe_allow_html=True)
r2[1].markdown(card("Max temp (24h)", f"{next24['temp'].max():.1f} °C",
                    f"min {next24['temp'].min():.1f} °C", "#e377c2"), unsafe_allow_html=True)
r2[2].markdown(card("Forecast accuracy", f"{100 - mape:.1f}%",
                    f"MAPE {mape:.2f}% · RMSE {rmse:,.0f} MW", "#17becf"), unsafe_allow_html=True)
r2[3].markdown(card("Load factor (24h)", f"{next24['forecast'].mean() / peak['forecast'] * 100:.0f}%",
                    "avg load ÷ peak load", "#7f7f7f"), unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- tabs
tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast", "🌦 Weather", "🕒 Demand patterns", "🧠 Insights & data"])

with tab1:
    left, right = st.columns([3, 1])
    with left:
        show = hist.iloc[-24 * 5:]
        fig = go.Figure()
        fig.add_scatter(x=future["local"], y=future["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=future["local"], y=future["lo"], fill="tonexty", fillcolor="rgba(214,39,40,0.15)",
                        line=dict(width=0), name="95% interval", hoverinfo="skip")
        fig.add_scatter(x=show["local"], y=show["demand"], name="Actual", line=dict(color="#1f77b4", width=2))
        fig.add_scatter(x=test["local"], y=bt, name="Backtest (last 24h)", line=dict(color="#2ca02c", dash="dot"))
        fig.add_scatter(x=future["local"], y=future["forecast"], name="Forecast", line=dict(color="#d62728", width=3))
        fig.add_vline(x=last_local, line_dash="dash", line_color="grey")
        fig.add_scatter(x=[peak["local"]], y=[peak["forecast"]], mode="markers+text", name="Peak",
                        marker=dict(size=12, color="gold", line=dict(width=2, color="#d62728")),
                        text=[f"Peak {peak['forecast']:,.0f} MW"], textposition="top center")
        fig.update_layout(height=470, yaxis_title="Demand (MW)", xaxis_title="Local time",
                          hovermode="x unified", legend=dict(orientation="h", y=1.1),
                          title="Actual demand vs forecast")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=util, number={"suffix": "%"},
            title={"text": "Peak vs recent max"},
            gauge={"axis": {"range": [0, 120]}, "bar": {"color": "#333"},
                   "steps": [{"range": [0, 70], "color": "#9be39b"},
                             {"range": [70, 90], "color": "#ffe08a"},
                             {"range": [90, 120], "color": "#f5a3a3"}]}))
        g.update_layout(height=270, margin=dict(t=60, b=10, l=20, r=20))
        st.plotly_chart(g, use_container_width=True)
        top3 = next24.nlargest(3, "forecast")
        st.markdown("**Top 3 peak hours**")
        for _, row in top3.iterrows():
            st.write(f"🔺 {row['local']:%a %H:%M} — {row['forecast']:,.0f} MW")

    fc = future.copy()
    fc["day"] = fc["local"].dt.strftime("%a %d %b")
    daily = fc.groupby("day", sort=False).agg(
        Peak_MW=("forecast", "max"), Average_MW=("forecast", "mean"),
        Energy_GWh=("forecast", lambda s: s.sum() / 1000),
        Max_temp_C=("temp", "max")).round(1).reset_index().rename(columns={"day": "Day"})
    st.subheader("Daily forecast summary")
    st.dataframe(daily, use_container_width=True, hide_index=True)

    bars = px.bar(future, x="local", y="forecast", color="forecast", color_continuous_scale="YlOrRd",
                  title="Hourly forecast (MW)", labels={"local": "Local time", "forecast": "MW"})
    bars.update_layout(height=320, coloraxis_showscale=False)
    st.plotly_chart(bars, use_container_width=True)

with tab2:
    w = pd.concat([hist[["local", "temp", "hum", "wind"]], future[["local", "temp", "hum", "wind"]]]).iloc[-24 * 5:]
    f2 = go.Figure()
    f2.add_scatter(x=w["local"], y=w["temp"], name="Temperature (°C)", line=dict(color="#ff7f0e"))
    f2.add_scatter(x=w["local"], y=w["hum"], name="Humidity (%)", yaxis="y2", line=dict(color="#1f77b4", dash="dot"))
    f2.add_vline(x=last_local, line_dash="dash", line_color="grey")
    f2.update_layout(height=380, title="Temperature & humidity (history + forecast)",
                     yaxis=dict(title="°C"), yaxis2=dict(title="%", overlaying="y", side="right"),
                     hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(f2, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.scatter(hist, x="temp", y="demand", color="hum",
                                   color_continuous_scale="Viridis",
                                   title="Temperature vs demand (colour = humidity)",
                                   labels=dict(temp="Temperature °C", demand="MW", hum="Humidity %")),
                        use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(w.iloc[-96:], x="local", y="wind", title="Wind speed (km/h)",
                               labels={"local": "Local time", "wind": "km/h"}), use_container_width=True)
    st.info(f"Correlation between temperature and demand: **{hist['temp'].corr(hist['demand']):.2f}**")

with tab3:
    p = hist.copy()
    p["hour"], p["date"] = p["local"].dt.hour, p["local"].dt.strftime("%d %b")
    p["type"] = np.where(p["local"].dt.dayofweek >= 5, "Weekend", "Weekday")
    c1, c2 = st.columns(2)
    with c1:
        heat = p.pivot_table(index="date", columns="hour", values="demand", sort=False)
        heat_points = (heat.rename_axis("date").reset_index()
                       .melt(id_vars="date", var_name="hour", value_name="demand")
                       .dropna())
        heat_points["hour"] = heat_points["hour"].astype(str)
        hour_order = [str(hour) for hour in heat.columns]
        date_order = heat.index.tolist()
        heatmap = px.scatter(
            heat_points, x="hour", y="date", color="demand",
            color_continuous_scale="YlOrRd",
            category_orders={"hour": hour_order, "date": date_order},
            hover_data={"demand": ":,.0f"},
            title="Demand heatmap (day × hour)")
        heatmap.update_traces(marker=dict(symbol="square", size=14, line=dict(width=0)))
        heatmap.update_layout(xaxis_title="Hour", yaxis_title="Date",
                              coloraxis_colorbar=dict(title="MW"),
                              yaxis=dict(autorange="reversed"))
        st.plotly_chart(heatmap, use_container_width=True)
    with c2:
        prof = p.groupby(["type", "hour"])["demand"].mean().reset_index()
        st.plotly_chart(px.line(prof, x="hour", y="demand", color="type", markers=True,
                                title="Average load profile: weekday vs weekend",
                                labels={"demand": "MW", "hour": "Hour of day"}), use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        ldc = np.sort(hist["demand"].values)[::-1]
        st.plotly_chart(px.area(x=np.linspace(0, 100, len(ldc)), y=ldc, title="Load duration curve",
                                labels={"x": "% of time", "y": "MW"}), use_container_width=True)
    with c4:
        st.plotly_chart(px.box(p, x="hour", y="demand", title="Demand spread by hour",
                               labels={"demand": "MW", "hour": "Hour"}), use_container_width=True)

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        imp = pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values("importance")
        st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                               title="What drives the forecast? (feature importance)"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(px.histogram(x=resid, nbins=12, title="Backtest error distribution (MW)",
                                     labels={"x": "Actual − forecast (MW)"}), use_container_width=True)
    st.subheader("Key statistics (last 21 days)")
    s = hist["demand"]
    stats = pd.DataFrame({"Metric": ["Mean demand", "Peak demand", "Minimum demand", "Std deviation",
                                     "Peak hour (avg)", "Records used"],
                          "Value": [f"{s.mean():,.0f} MW", f"{s.max():,.0f} MW", f"{s.min():,.0f} MW",
                                    f"{s.std():,.0f} MW",
                                    f"{hist.groupby(hist['local'].dt.hour)['demand'].mean().idxmax()}:00",
                                    f"{len(hist):,} hourly rows"]})
    st.dataframe(stats, use_container_width=True, hide_index=True)
    out = future[["local", "temp", "hum", "forecast", "lo", "hi"]].round(1)
    out.columns = ["Local time", "Temp °C", "Humidity %", "Forecast MW", "Lower MW", "Upper MW"]
    st.subheader("Forecast data")
    st.dataframe(out, use_container_width=True, hide_index=True, height=300)
    st.download_button("⬇ Download forecast CSV", out.to_csv(index=False), "forecast.csv")
    st.caption("Model: Gradient Boosting regressor on hour-of-day, day-of-week, temperature, humidity and "
               "cooling degrees. Uncertainty band = ±1.96 × backtest residual std, widening with horizon.")
