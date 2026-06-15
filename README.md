# 🌾 Crop Yield Prediction & Agricultural Analytics Platform

An end-to-end machine learning platform that predicts crop yield from weather,
soil and fertilizer inputs, and serves the model through a **FastAPI** API and a
**Streamlit** analytics dashboard. Built to be runnable out-of-the-box: if no
real dataset is present, a realistic synthetic FAO/USDA-style dataset is
generated so training, the API and the dashboard all work immediately.

> Bridges agricultural domain knowledge (NPK response, growing-degree-days,
> soil quality, water availability) with a reproducible data-science workflow.

## Features

- **Yield prediction** with a `RandomForestRegressor`, returning a point
  estimate **plus a confidence interval** derived from the spread of the tree
  ensemble.
- **FastAPI** service: `POST /predict`, `POST /predict/batch`, `GET /metrics`,
  `POST /ab-test`, interactive docs at `/docs`.
- **Streamlit dashboard**: yield maps, feature importance, an interactive
  what-if scenario tool (with a nitrogen response curve), and an A/B testing
  panel.
- **A/B testing framework** (`src/ab_testing.py`): Welch's t-test, Cohen's d
  effect size and confidence intervals for comparing fertilizer strategies —
  both as a dataset split and a model-driven single-field comparison.
- **PostgreSQL** logging of predictions (optional; SQLite fallback for local
  dev).
- **Docker / docker-compose**, **CI** (lint + tests), and a full **pytest**
  suite.

## Architecture

```
crop-yield-predictor/
├── data/                    # Raw + processed data (gitignored, regenerated)
├── notebooks/               # EDA & feature engineering
│   └── 01_eda.ipynb
├── src/
│   ├── config.py            # Paths & settings (env-overridable)
│   ├── data_gen.py          # Synthetic FAO/USDA-style dataset generator
│   ├── pipeline.py          # Data ingestion & preprocessing
│   ├── features.py          # Feature engineering (soil, weather, crop type)
│   ├── model.py             # Model training, evaluation & prediction + CI
│   ├── ab_testing.py        # A/B testing framework
│   ├── db.py                # Optional Postgres prediction logging
│   ├── schemas.py           # Pydantic request/response models
│   └── api.py               # FastAPI endpoints
├── app/
│   └── dashboard.py         # Streamlit dashboard
├── tests/                   # pytest suite
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Quickstart (local)

```bash
# 1. Install
make install            # or: pip install -r requirements-dev.txt

# 2. Generate data + train the model (creates data/ and artifacts/)
make train              # python -m src.model

# 3a. Run the API
make api                # http://localhost:8000/docs

# 3b. Run the dashboard (in another terminal)
make dashboard          # http://localhost:8501
```

The first call to the API or dashboard will auto-train a model if one does not
already exist, so step 2 is optional.

## Quickstart (Docker)

```bash
docker compose up --build
```

- API → http://localhost:8000/docs
- Dashboard → http://localhost:8501
- PostgreSQL → localhost:5432 (`crop` / `crop`)

## API examples

Predict a single field:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "crop_type": "maize", "soil_type": "loam", "region": "US-Midwest",
    "rainfall_mm": 720, "avg_temp_c": 22.5, "soil_ph": 6.4,
    "fertilizer_n": 140, "irrigation": 1, "confidence": 0.9
  }'
```

```json
{
  "prediction": 9.41,
  "lower": 8.62,
  "upper": 10.20,
  "std": 0.48,
  "unit": "t/ha",
  "confidence": 0.9
}
```

Compare two nitrogen strategies for one field (A/B test):

```bash
curl -s -X POST http://localhost:8000/ab-test \
  -H "Content-Type: application/json" \
  -d '{
    "base": {"crop_type":"maize","soil_type":"loam","rainfall_mm":700,
             "avg_temp_c":22,"soil_ph":6.4,"fertilizer_n":100},
    "lever": "fertilizer_n", "control_value": 60, "treatment_value": 180
  }'
```

## Using real data

Drop a CSV with the columns listed in `src/pipeline.REQUIRED_COLUMNS` (plus the
`yield_t_per_ha` target) at `data/raw/crop_yield_raw.csv`, then run
`make train`. Suitable public sources:

- [USDA Crop Production](https://quickstats.nass.usda.gov/)
- [FAOSTAT](https://www.fao.org/faostat/en/#data/QCL)

You will typically join yield records with weather (e.g. NOAA/NASA POWER) and
soil (e.g. SoilGrids) data on location and season.

## Modeling notes

- **Uncertainty**: each tree in the forest produces a prediction; the mean is
  the point estimate and the std drives a normal-approximation confidence
  interval (`src/model.predict_with_interval`).
- **Domain features**: `total_npk`, `n_to_p_ratio`, `growing_degree_days`,
  `water_availability`, `ph_deviation` (`src/features.add_domain_features`).
- **Evaluation**: 80/20 hold-out split with RMSE, MAE and R²; metrics and
  feature importances are written to `artifacts/metrics.json`.

## Development

```bash
make lint     # ruff check .
make test     # pytest
make format   # ruff format .
```

## License

MIT
