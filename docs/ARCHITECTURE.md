# MediTrack System Architecture (v1.0 — 100% Complete)

```mermaid
flowchart LR
    A["S2 DHIS2 Raw Data<br/>(457,225 records · 1,091 clinics · 16 districts · 36 products)"] --> B["Preprocessing & Encoding<br/>(src/data/preprocess.py)"]
    B --> C["Leakage-Free Feature Engineering v2<br/>(19 backward-looking features, t ≤ T)"]
    C --> D["data/processed/features_dataset.parquet"]

    D --> E["Model Training & Tournament<br/>(train.py · benchmark.py)"]
    E --> F["Walk-Forward Temporal CV<br/>(3 expanding windows)"]
    E --> G["Probability Calibration<br/>(calibrate.py: Platt & Isotonic)"]
    G --> H["Threshold Optimization<br/>(thresholds.py)"]

    G --> I["Models Artifacts<br/>(RF · Calibrated Isotonic · HistGBM)"]
    I --> J["Inference Engine<br/>(src/ml/predict.py)"]
    I --> K["SHAP Explainability<br/>(src/ml/explain.py)"]
    J --> L["Prescriptive Engine<br/>(prescriptive.py: ROQ + Haversine Rebalancing)"]
    J --> M["Monte Carlo Simulator<br/>(simulation.py: Demand & Lead-Time Shocks)"]
    J --> N["Alerting Engine<br/>(src/alerts/notifier.py: SMS/Email/Webhook)"]

    L --> O["FastAPI REST API<br/>(api/main.py — 12 OpenAPI endpoints)"]
    M --> O
    N --> O
    K --> P["7-View Streamlit Dashboard<br/>(dashboard/app.py — Native charts, zero CDN JS)"]
    L --> P
    M --> P
    N --> P
```

## Layer Breakdown
1. **Data & Feature Layer (`src/data/`)**: Ingests the authentic Sierra Leone S2 DHIS2 longitudinal dataset (Oct 2019 – Nov 2023), validates schemas, encodes categorical metadata (`district`, `facility_type`), and builds 19 strictly historical features ($t \le T$) plus the forward target `is_stockout_next_month` ($T+1$).
2. **ML & Calibration Layer (`src/ml/`)**:
   - `train.py`: Balanced Random Forest baseline on strict chronological split (2019–2022 train / 2023 holdout).
   - `benchmark.py`: 3-model tournament (`RandomForestClassifier`, `HistGradientBoostingClassifier`, `LogisticRegression`) plus 3-fold expanding walk-forward CV.
   - `calibrate.py`: Platt Scaling (Sigmoid) and Isotonic Regression calibrated on chronological 2022 validation window (`PredefinedSplit`), exporting `outputs/calibration_results.json` and `outputs/calibration_curve.png`.
   - `thresholds.py`: Threshold sweep across `[0.05, 0.90]` identifying F1-optimal, high-recall screening ($\ge 80\%$), and cost-sensitive (`FN = 5 × FP`) cutoffs.
   - `explain.py`: Global and local SHAP `TreeExplainer` attributions with plain-language narratives.
3. **Prescriptive & Simulation Layer (`src/ml/`)**:
   - `prescriptive.py`: Order-Up-To / Safety Stock (ROQ) calculator, zero-demand runway capping (`365.0` days), real Haversine great-circle distance (km) donor ranking, and greedy non-double-counting district batch rebalancing plan.
   - `simulation.py`: Vectorized Monte Carlo engine simulating stochastic daily demand and variable supplier lead times across 4 disruption scenarios.
4. **Alerting Layer (`src/alerts/`)**:
   - `notifier.py`: Severity tiers (`CRITICAL`, `WARNING`, `WATCH`, `OK`), SHA-256 alert ID deduplication, SMS ($\le 160$ chars), Email, and Webhook JSON payloads, plus persistent audit trail (`outputs/alert_history.json`).
5. **Serving & UI Layer (`api/`, `dashboard/`)**:
   - `api/main.py` & `api/schemas.py`: Production FastAPI microservice with strict Pydantic validation and OpenAPI docs (`/docs`).
   - `dashboard/app.py`: 7-view Streamlit interface built exclusively with native Streamlit charts and maps (`st.line_chart`, `st.bar_chart`, `st.map`) to prevent dynamic CDN chunk errors on Streamlit Cloud.
6. **Automation & Delivery (`run_pipeline.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`)**: One-command pipeline (`--fast` and full rebuild), containerized deployment for both services, and GitHub Actions CI running `pytest` on every push.
