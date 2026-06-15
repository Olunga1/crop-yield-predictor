"""Streamlit dashboard for the crop yield prediction platform.

Tabs:
- Yield Maps: geospatial view of observed/predicted yields.
- Feature Importance: what drives the model's predictions.
- What-if Tool: interactive single-field yield prediction with confidence band.
- A/B Testing: compare two fertilizer strategies statistically.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Allow running via `streamlit run app/dashboard.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import (
    ab_testing,  # noqa: E402
    pipeline,  # noqa: E402
)
from src import model as model_module  # noqa: E402
from src.config import CROP_TYPES, SOIL_TYPES  # noqa: E402
from src.data_gen import REGIONS  # noqa: E402

st.set_page_config(page_title="Crop Yield Analytics", page_icon="🌾", layout="wide")


@st.cache_data(show_spinner=True)
def load_data() -> pd.DataFrame:
    return pipeline.run()


@st.cache_resource(show_spinner=True)
def load_model():
    return model_module.load_model()


@st.cache_data(show_spinner=True)
def load_metrics() -> dict:
    import json

    from src.config import METRICS_PATH

    result = model_module.train() if not _metrics_exist() else None
    if result is not None:
        return {"metrics": result.metrics, "feature_importances": result.feature_importances}
    with open(METRICS_PATH) as fh:
        return json.load(fh)


def _metrics_exist() -> bool:
    from src.config import METRICS_PATH

    return METRICS_PATH.exists()


df = load_data()
model = load_model()
meta = load_metrics()

st.title("🌾 Crop Yield Prediction & Agricultural Analytics")
m = meta["metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model R²", f"{m['r2']:.3f}")
c2.metric("RMSE (t/ha)", f"{m['rmse']:.3f}")
c3.metric("MAE (t/ha)", f"{m['mae']:.3f}")
c4.metric("Training rows", f"{m['n_train']:,}")

tab_map, tab_imp, tab_whatif, tab_ab = st.tabs(
    ["🗺️ Yield Maps", "📊 Feature Importance", "🧪 What-if Tool", "⚗️ A/B Testing"]
)

with tab_map:
    st.subheader("Observed yields by location")
    crop_filter = st.multiselect("Crops", CROP_TYPES, default=CROP_TYPES)
    sub = df[df["crop_type"].isin(crop_filter)]
    sample = sub.sample(min(3000, len(sub)), random_state=0)
    fig = px.scatter_mapbox(
        sample,
        lat="latitude",
        lon="longitude",
        color="yield_t_per_ha",
        size="yield_t_per_ha",
        hover_data=["crop_type", "soil_type", "region", "yield_t_per_ha"],
        color_continuous_scale="YlGn",
        zoom=1,
        height=520,
    )
    fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average yield by region & crop")
    pivot = sub.pivot_table(
        index="region", columns="crop_type", values="yield_t_per_ha", aggfunc="mean"
    ).round(2)
    st.dataframe(pivot, use_container_width=True)

with tab_imp:
    st.subheader("What drives yield? (model feature importance)")
    importances = meta["feature_importances"]
    imp_df = (
        pd.DataFrame({"feature": list(importances), "importance": list(importances.values())})
        .sort_values("importance", ascending=True)
        .tail(20)
    )
    fig = px.bar(imp_df, x="importance", y="feature", orientation="h", height=600)
    st.plotly_chart(fig, use_container_width=True)

with tab_whatif:
    st.subheader("Predict yield for a single field")
    col1, col2, col3 = st.columns(3)
    with col1:
        crop = st.selectbox("Crop type", CROP_TYPES)
        soil = st.selectbox("Soil type", SOIL_TYPES)
        region = st.selectbox("Region", list(REGIONS))
        year = st.number_input("Year", 1980, 2100, 2024)
    with col2:
        rainfall = st.slider("Rainfall (mm)", 100, 1400, 720)
        temp = st.slider("Avg temp (°C)", 8.0, 36.0, 22.5)
        sunlight = st.slider("Sunlight (hrs)", 3.5, 11.0, 8.0)
        ph = st.slider("Soil pH", 4.2, 8.5, 6.4)
    with col3:
        om = st.slider("Organic matter (%)", 0.5, 7.5, 3.5)
        n = st.slider("Nitrogen (kg/ha)", 0, 260, 140)
        p = st.slider("Phosphorus (kg/ha)", 0, 140, 50)
        k = st.slider("Potassium (kg/ha)", 0, 180, 60)
    colx, coly = st.columns(2)
    irrigation = colx.checkbox("Irrigated", value=True)
    confidence = coly.select_slider("Confidence", [0.80, 0.90, 0.95, 0.99], value=0.90)

    row = pd.DataFrame(
        [
            {
                "crop_type": crop,
                "soil_type": soil,
                "region": region,
                "year": year,
                "rainfall_mm": rainfall,
                "avg_temp_c": temp,
                "sunlight_hours": sunlight,
                "soil_ph": ph,
                "soil_organic_matter": om,
                "fertilizer_n": n,
                "fertilizer_p": p,
                "fertilizer_k": k,
                "irrigation": int(irrigation),
                "pesticide_kg": 2.5,
            }
        ]
    )
    pred = model_module.predict_with_interval(model, row, confidence=confidence).iloc[0]
    st.metric(
        "Predicted yield (t/ha)",
        f"{pred['prediction']:.2f}",
        delta=f"± {pred['upper'] - pred['prediction']:.2f}",
    )
    st.caption(
        f"{int(confidence*100)}% confidence interval: "
        f"[{pred['lower']:.2f}, {pred['upper']:.2f}] t/ha"
    )

    st.markdown("**Nitrogen response curve (this field)**")
    n_grid = list(range(0, 261, 20))
    curve_rows = pd.concat([row] * len(n_grid), ignore_index=True)
    curve_rows["fertilizer_n"] = n_grid
    curve = model_module.predict_with_interval(model, curve_rows, confidence=confidence)
    curve["fertilizer_n"] = n_grid
    fig = px.line(curve, x="fertilizer_n", y="prediction", markers=True)
    fig.add_scatter(x=curve["fertilizer_n"], y=curve["upper"], mode="lines", name="upper")
    fig.add_scatter(x=curve["fertilizer_n"], y=curve["lower"], mode="lines", name="lower")
    st.plotly_chart(fig, use_container_width=True)

with tab_ab:
    st.subheader("Compare two fertilizer strategies")
    mode = st.radio("Comparison mode", ["Model-driven (single field)", "Dataset split"])
    if mode == "Model-driven (single field)":
        col1, col2 = st.columns(2)
        lever = col1.selectbox(
            "Lever", ["fertilizer_n", "fertilizer_p", "fertilizer_k", "irrigation"]
        )
        control_v = col1.number_input("Control value", value=80.0)
        treatment_v = col2.number_input("Treatment value", value=160.0)
        base = pd.DataFrame(
            [
                {
                    "crop_type": "maize",
                    "soil_type": "loam",
                    "region": "US-Midwest",
                    "year": 2024,
                    "rainfall_mm": 700,
                    "avg_temp_c": 22.0,
                    "sunlight_hours": 8.0,
                    "soil_ph": 6.4,
                    "soil_organic_matter": 3.5,
                    "fertilizer_n": 100,
                    "fertilizer_p": 50,
                    "fertilizer_k": 60,
                    "irrigation": 1,
                    "pesticide_kg": 2.5,
                }
            ]
        )
        if st.button("Run A/B test"):
            res = ab_testing.compare_strategies_with_model(
                base, lever, control_v, treatment_v, fitted_model=model
            )
            st.json(res.as_dict())
            st.success(
                f"Treatment lift: {res.abs_lift:+.3f} t/ha "
                f"({res.pct_lift:+.1f}%), p={res.p_value:.4g} "
                f"{'(significant)' if res.significant else '(not significant)'}"
            )
    else:
        lever = st.selectbox(
            "Lever", ["fertilizer_n", "fertilizer_p", "fertilizer_k"], key="ds_lever"
        )
        threshold = st.slider("Threshold", 0, 200, 100)
        res = ab_testing.compare_by_threshold(df, lever, threshold)
        st.json(res.as_dict())
        st.success(
            f"High vs low {lever}: {res.abs_lift:+.3f} t/ha "
            f"({res.pct_lift:+.1f}%), p={res.p_value:.4g}"
        )
