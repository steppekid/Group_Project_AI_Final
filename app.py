"""BishkekAir dashboard (Streamlit).

Run from the project folder:   streamlit run app.py

Connects three parts of the project:
  * src/forecast.py   - ML forecast (Emir)                    -> required
  * src/advisor.py    - rule-based health advisor (Kairat)    -> optional, plugs in automatically
  * src/assistant.py  - LLM assistant (Asylbek)               -> optional, plugs in automatically
The expected functions are described in README.md, section "Integration contract".
"""
import importlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.aqi import COLORS, PM25_BREAKPOINTS, pm25_to_aqi, pm25_to_category
from src.forecast import forecast_summary_for_llm, get_forecast

st.set_page_config(page_title="BishkekAir", page_icon="🌫️", layout="wide")

CATEGORY_TEXT = {  # EPA general guidance, shown under the gauge
    "Good": "Air quality is satisfactory.",
    "Moderate": "Acceptable. Unusually sensitive people should consider reducing long outdoor exertion.",
    "Unhealthy for Sensitive Groups": "Children, older adults and people with heart or lung disease should reduce outdoor exertion.",
    "Unhealthy": "Everyone may feel effects. Sensitive groups should avoid long outdoor exertion.",
    "Very Unhealthy": "Health alert: everyone should avoid long or heavy outdoor exertion.",
    "Hazardous": "Emergency conditions: everyone should stay indoors and keep activity low.",
}


# ------------------------------------------------------------------ optional modules
def _optional(module, func):
    try:
        return getattr(importlib.import_module(module), func)
    except (ImportError, AttributeError):
        return None


advise = _optional("src.advisor", "advise")
answer = _optional("src.assistant", "answer")
explain = _optional("src.advisor", "explain")
engine_name = _optional("src.assistant", "engine_name")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_history():
    try:
        return pd.read_csv(C.PROCESSED, parse_dates=["time"], index_col="time")
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def default_replay_time():
    """08:00 on the most polluted day of the test period - a good demo day."""
    h = load_history()
    obs = h["pm25_obs"].dropna()
    test = obs[obs.index >= pd.Timestamp(C.TEST_START)]
    test = test[test.index <= obs.index.max() - pd.Timedelta(hours=72)]
    day = (test if len(test) else obs).resample("D").mean().idxmax()
    return day + pd.Timedelta(hours=8)


@st.cache_data(ttl=900, show_spinner="Running the forecast model ...")
def run_forecast(mode, issue_time, hours):
    fc = get_forecast(mode=mode, issue_time=issue_time, hours=hours)
    return fc, dict(fc.attrs)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("BishkekAir")
st.sidebar.caption("AI smog forecaster and health advisor for Bishkek")

hist = load_history()
if hist is None:
    st.error("No data found. Run `python -m src.data_pipeline`, `python -m src.train` and `python -m src.evaluate` first.")
    st.stop()

mode_label = st.sidebar.radio("Data mode", ["Replay (offline demo)", "Live"], index=0,
                              help="Replay runs the model on a past day and shows what actually happened. "
                                   "Live needs internet.")
mode = "live" if mode_label == "Live" else "replay"
issue_time = None
if mode == "replay":
    d0 = default_replay_time()
    first, last = hist["pm25_obs"].dropna().index[[0, -1]]
    day = st.sidebar.date_input("Forecast date", d0.date(), min_value=(first + pd.Timedelta(days=4)).date(),
                                max_value=(last - pd.Timedelta(days=1)).date())
    hour = st.sidebar.slider("Forecast issued at (hour)", 0, 23, int(d0.hour))
    issue_time = pd.Timestamp(day) + pd.Timedelta(hours=hour)
hours = st.sidebar.select_slider("Forecast length", [24, 48, 72], value=72, format_func=lambda h: f"{h} h")

st.sidebar.divider()
st.sidebar.subheader("Your profile")
profile = {
    "age_group": st.sidebar.selectbox("Age group", ["adult", "child", "senior"],
                                      format_func=str.capitalize),
    "conditions": st.sidebar.multiselect("Health conditions", ["asthma", "heart", "pregnant"],
                                         format_func=str.capitalize),
    "activity": st.sidebar.selectbox("Planned activity", ["walk", "run", "commute", "outdoor_kids", "none"],
                                     format_func=lambda a: {"walk": "Walk", "run": "Run / sport",
                                                            "commute": "Commute",
                                                            "outdoor_kids": "Children playing outside",
                                                            "none": "Staying in"}[a]),
}
st.sidebar.divider()
st.sidebar.caption("Not medical advice. Forecasts are model estimates.")

# ------------------------------------------------------------------ forecast
fc, attrs = run_forecast(mode, issue_time, hours)
if mode == "live" and attrs.get("mode") != "live":
    st.warning("Live data is unavailable (no internet?). Showing replay of the latest stored data instead.")
issued = pd.Timestamp(attrs["issue_time"])
now_pm = attrs.get("latest_obs", np.nan)
now_cat = pm25_to_category(now_pm) if pd.notna(now_pm) else None
next24 = fc[fc.horizon <= 24]
peak = next24.loc[next24.pm25.idxmax()]
day_hours = next24[(next24.time.dt.hour >= 7) & (next24.time.dt.hour <= 21)]
best = day_hours.loc[day_hours.pm25.idxmin()] if len(day_hours) else next24.loc[next24.pm25.idxmin()]
unhealthy_hours = int((next24.pm25 >= 55.5).sum())

st.title("BishkekAir: air quality forecast for Bishkek")
st.caption(f"{'Replay' if attrs['mode'] == 'replay' else 'Live'} forecast issued {issued:%A %d %B %Y, %H:%M} "
           f"(Bishkek time) · ground truth: US Embassy monitor · model input: CAMS via Open-Meteo")

# ------------------------------------------------------------------ top row
g, k = st.columns([1, 2])
with g:
    aqi_now = pm25_to_aqi(now_pm) if pd.notna(now_pm) else 0
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=aqi_now,
        number={"suffix": " AQI", "font": {"size": 34}},
        gauge={"axis": {"range": [0, 500], "tickvals": [0, 50, 100, 150, 200, 300, 500]},
               "bar": {"color": "#222222", "thickness": 0.25},
               "steps": [{"range": [lo, hi], "color": COLORS[cat]}
                         for (_, _, lo, hi, cat) in PM25_BREAKPOINTS]},
    ))
    gauge.update_layout(height=230, margin=dict(t=20, b=10, l=30, r=30))
    if now_cat:
        st.markdown(f"#### Now: {now_cat}\nPM2.5 **{now_pm:.0f} µg/m³** measured at {issued:%H:%M}")
    st.plotly_chart(gauge, use_container_width=True)
    if now_cat:
        st.caption(CATEGORY_TEXT[now_cat])
with k:
    st.write("")
    a, b, c = st.columns(3)
    a.metric("Peak in next 24 h", f"AQI {pm25_to_aqi(peak.pm25)}")
    a.caption(f"{peak.time:%a %H:%M} · {peak.category}")
    b.metric("Unhealthy hours (next 24 h)", f"{unhealthy_hours} h")
    b.caption("PM2.5 ≥ 55.5 µg/m³")
    c.metric("Cleanest daytime hour", f"{best.time:%a %H:%M}")
    c.caption(f"AQI {pm25_to_aqi(best.pm25)} · {best.category}")
    # hourly category strip
    strip = go.Figure(go.Bar(
        x=fc.time, y=[1] * len(fc), marker_color=[COLORS[c] for c in fc.category],
        customdata=np.stack([fc.pm25, fc.aqi, fc.category], axis=1),
        hovertemplate="%{x|%a %H:%M}<br>PM2.5 %{customdata[0]} µg/m³<br>AQI %{customdata[1]} · %{customdata[2]}<extra></extra>",
    ))
    strip.update_layout(height=110, margin=dict(t=30, b=10, l=10, r=10), bargap=0.05,
                        title=dict(text="Hour-by-hour AQI category", font=dict(size=13)),
                        yaxis=dict(visible=False), xaxis=dict(tickformat="%a %H:%M"), plot_bgcolor="white")
    st.plotly_chart(strip, use_container_width=True)

# ------------------------------------------------------------------ tabs
t_fc, t_adv, t_chat, t_ins, t_map = st.tabs(
    ["📈 Forecast", "🩺 Health advice", "💬 Ask the assistant", "📊 Model insights", "🗺️ Map"])

with t_fc:
    fig = go.Figure()
    ymax = max(fc.pm25_high.max(), fc.actual.max() if fc.actual.notna().any() else 0, 60) * 1.1
    for lo, hi, _, _, cat in PM25_BREAKPOINTS:  # faint AQI bands in the background
        if lo < ymax:
            fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=COLORS[cat], opacity=0.10, line_width=0,
                          annotation_text=cat, annotation_position="top left",
                          annotation_font=dict(size=9, color="#666"))
    fig.add_trace(go.Scatter(x=pd.concat([fc.time, fc.time[::-1]]),
                             y=pd.concat([fc.pm25_high, fc.pm25_low[::-1]]),
                             fill="toself", fillcolor="rgba(31,59,87,0.15)", line=dict(width=0),
                             hoverinfo="skip", name="80% range"))
    fig.add_trace(go.Scatter(x=fc.time, y=fc.pm25, name="BishkekAir forecast", line=dict(color="#1f3b57", width=3)))
    fig.add_trace(go.Scatter(x=fc.time, y=fc.cams_pm25, name="CAMS (Open-Meteo)",
                             line=dict(color="#777", width=1.5, dash="dash")))
    if fc.actual.notna().any():
        fig.add_trace(go.Scatter(x=fc.time, y=fc.actual, name="Actually measured", mode="lines+markers",
                                 line=dict(color="black", width=1.5), marker=dict(size=4)))
    fig.update_layout(height=430, margin=dict(t=30, b=10), yaxis_title="PM2.5 (µg/m³)",
                      yaxis_range=[0, ymax], hovermode="x unified", plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
    if fc.actual.notna().any():
        both = fc.dropna(subset=["actual", "cams_pm25"])
        m_ml = (both.pm25 - both.actual).abs().mean()
        m_cams = (both.cams_pm25 - both.actual).abs().mean()
        st.info(f"On this replay day, the BishkekAir forecast was off by **{m_ml:.1f} µg/m³** on average "
                f"vs **{m_cams:.1f} µg/m³** for raw CAMS (mean absolute error over {len(both)} hours).")
    with st.expander("Forecast table"):
        st.dataframe(fc[["time", "pm25", "pm25_low", "pm25_high", "aqi", "category", "cams_pm25", "actual"]],
                     hide_index=True, use_container_width=True)

advice = []
with t_adv:
    if advise is None:
        st.info("The health advisor (Kairat) is not connected yet. Add `src/advisor.py` with an "
                "`advise(forecast, profile)` function and refresh the page.")
    else:
        try:
            advice = advise(fc, profile) or []
        except Exception as e:  # noqa: BLE001
            st.error(f"Advisor error: {e}")
        if advice and advice[0].get("risk"):
            st.markdown(f"**Your risk level for the next 24 hours: {advice[0]['risk']}**")
        for item in sorted(advice, key=lambda a: -a.get("severity", 0)):
            sev = item.get("severity", 0)
            box = st.error if sev >= 3 else st.warning if sev >= 2 else st.success
            when = f" · {item['time']}" if item.get("time") else ""
            box(f"**{item.get('title', 'Advice')}**{when}\n\n{item.get('advice', '')}")
            if item.get("rule"):
                st.caption(f"Rule fired: {item['rule']}")
        if not advice:
            st.write("No advice returned for this profile.")
        if explain is not None:
            with st.expander("How the expert system reached this (facts, rules fired, reasoning)"):
                st.code(explain(fc, profile), language=None)

with t_chat:
    if answer is None:
        st.info("The AI assistant (Asylbek) is not connected yet. Add `src/assistant.py` with an "
                "`answer(question, forecast_text, advice, forecast)` function and refresh the page.")
    else:
        if engine_name is not None:
            st.caption(f"Engine: {engine_name()} · answers in English, Russian or Kyrgyz")
        if "chat" not in st.session_state:
            st.session_state.chat = []
        examples = ["Can I go for a run tomorrow morning?", "Когда лучше проветрить квартиру?",
                    "Эртең менен балам менен сейилдесем болобу?"]
        cols = st.columns(len(examples))
        pressed = [c.button(e, use_container_width=True) for c, e in zip(cols, examples)]  # render all
        clicked = next((e for e, p in zip(examples, pressed) if p), None)
        for role, msg in st.session_state.chat:
            st.chat_message(role).write(msg)
        q = st.chat_input("Ask about the air, e.g. 'Can I take my child for a walk tomorrow morning?'") or clicked
        if q:
            st.chat_message("user").write(q)
            with st.spinner("Thinking ..."):
                try:
                    reply = answer(q, forecast_summary_for_llm(fc), advice, forecast=fc)
                except Exception as e:  # noqa: BLE001
                    reply = f"Sorry, the assistant is unavailable right now ({e})."
            st.chat_message("assistant").write(reply)
            st.session_state.chat += [("user", q), ("assistant", reply)]

with t_ins:
    left, right = st.columns(2)
    with left:
        st.subheader("When is the air worst?")
        obs = hist["pm25_obs"].dropna()
        obs = obs[obs.index.month.isin([10, 11, 12, 1, 2, 3, 4])]
        piv = obs.groupby([obs.index.dayofweek, obs.index.hour]).mean().unstack()
        hm = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns),
                                  y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                  colorscale="Greys", colorbar=dict(title="µg/m³"),
                                  hovertemplate="%{y} %{x}: %{z:.0f} µg/m³<extra></extra>"))
        hm.update_layout(height=320, margin=dict(t=10, b=10), yaxis_autorange="reversed",
                         xaxis=dict(title="Hour of day", tickmode="linear", dtick=3, ticksuffix=":00"))
        st.plotly_chart(hm, use_container_width=True)
        st.caption("Average measured PM2.5 by weekday and hour, heating season (Oct–Apr).")
    with right:
        st.subheader("CAMS vs. ground station")
        m = hist[["pm25_obs", "cams_pm2_5"]].dropna().resample("MS").mean()
        cv = go.Figure()
        cv.add_trace(go.Scatter(x=m.index, y=m.pm25_obs, name="Embassy measured", line=dict(color="black")))
        cv.add_trace(go.Scatter(x=m.index, y=m.cams_pm2_5, name="CAMS estimate", line=dict(color="#888", dash="dash")))
        cv.update_layout(height=320, margin=dict(t=10, b=10), yaxis_title="Monthly mean PM2.5 (µg/m³)",
                         plot_bgcolor="white", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(cv, use_container_width=True)
        st.caption("Why we correct CAMS: the global model misses part of Bishkek's winter smog.")

    st.subheader("How accurate is the model? (held-out test period)")
    metrics_file = C.REPORTS_DIR / "metrics.csv"
    if metrics_file.exists():
        mt = pd.read_csv(metrics_file)
        mt = mt[(mt.period == "all") & (mt.horizon != "all")].copy()
        mt["horizon"] = mt.horizon.astype(int)
        names = ["Persistence", "CAMS (raw)", "ML causal", "ML corrected"]
        styles = {"Persistence": ("#aaa", "dot"), "CAMS (raw)": ("#777", "dash"),
                  "ML causal": ("#6a8caf", "solid"), "ML corrected": ("#1f3b57", "solid")}
        ac = go.Figure()
        for n in names:
            ac.add_trace(go.Scatter(x=mt.horizon, y=mt[f"{n}|MAE"], name=n, mode="lines+markers",
                                    line=dict(color=styles[n][0], dash=styles[n][1], width=2.5)))
        ac.update_layout(height=340, margin=dict(t=10, b=10), xaxis_title="Hours ahead",
                         yaxis_title="Mean absolute error (µg/m³)", plot_bgcolor="white",
                         legend=dict(orientation="h", y=1.12))
        st.plotly_chart(ac, use_container_width=True)
        st.caption("Lower is better. All methods scored on the same hours against US Embassy measurements.")
    else:
        st.info("Run `python -m src.evaluate` to show accuracy results here.")
    imp = C.FIGURES_DIR / "5_feature_importance.png"
    if imp.exists():
        with st.expander("What drives the forecast (feature importance)"):
            st.image(str(imp))

with t_map:
    cat_color = COLORS.get(now_cat, "#999999")
    mp = go.Figure(go.Scattermap(
        lat=[C.LAT], lon=[C.LON], mode="markers+text",
        marker=dict(size=40, color=cat_color, opacity=0.75),
        text=[f"AQI {aqi_now}"], textposition="top center", textfont=dict(size=14, color="black"),
        hovertext=[f"US Embassy monitor<br>PM2.5 {now_pm:.0f} µg/m³ · {now_cat}"], hoverinfo="text",
    ))
    mp.update_layout(map=dict(style="open-street-map", center=dict(lat=42.87, lon=74.59), zoom=10.5),
                     height=480, margin=dict(t=0, b=0, l=0, r=0))
    st.plotly_chart(mp, use_container_width=True)
    st.caption("Measurement location: US Embassy, south Bishkek. One monitoring site cannot capture differences "
               "between districts; areas that heat with coal are often more polluted.")

st.divider()
st.caption("BishkekAir · COMP3071 Group AKA · Data: US Embassy Bishkek (AirNow), CAMS via Open-Meteo (CC BY 4.0), "
           "ERA5 weather · AQI: US EPA (2024 PM2.5 breakpoints) · Not medical advice.")
