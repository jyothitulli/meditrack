# MediTrack: Explainable ML Early Warning & Prescriptive Supply Chain System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-32%2F32%20Passing-brightgreen.svg)]()
[![API](https://img.shields.io/badge/FastAPI-12%20Endpoints-009688.svg)](docs/API_REFERENCE.md)
[![Data](https://img.shields.io/badge/Data-Dryad%20(S2%20DHIS2)-0B7285.svg)](https://doi.org/10.5061/dryad.h9w0vt4tw)

> **Status**: **100% Complete (v1.0)** — Benchmarked, Calibrated, Threshold-Optimized, Simulation-Backed, Geospatial Rebalancing, Multi-Channel Alerting, FastAPI REST API, Dockerized & CI-Verified.

---

## 1. Overview
MediTrack forecasts next-month essential medicine stock-out risk across **1,091** public health facilities, **16** districts, and **36** essential medicines in Sierra Leone (457,225 monthly DHIS2 records, Oct 2019 – Nov 2023), and translates predictions into concrete operational actions:
- **Order Quantities (ROQ)** with 95% cycle service-level safety stock
- **Distance-Aware Lateral Stock Transfers** (Haversine km, non-double-counting batch plans, GPS map)
- **Monte Carlo Stress Testing** under demand surges and supplier delays
- **Deduplicated Alerts** (SMS ≤160 chars, Email, Webhook JSON + audit log)
- **12-Endpoint FastAPI Microservice** for HIS/DHIS2 integration

---

## 2. Repository Structure

```text
meditrack/
├── api/
│   ├── main.py                      # FastAPI REST API (12 OpenAPI endpoints)
│   └── schemas.py                   # Strict Pydantic request/response schemas
├── dashboard/
│   └── app.py                       # 7-view Streamlit dashboard (native charts, zero Plotly JS errors)
├── src/
│   ├── alerts/
│   │   └── notifier.py              # Alert severity tiers, dedup, SMS/Email/Webhook, audit trail
│   ├── data/
│   │   ├── preprocess.py            # S2 DHIS2 ingestion, validation & encoding
│   │   └── feature_engineering.py   # 19 leakage-free v2 temporal/seasonal features
│   ├── ml/
│   │   ├── train.py                 # Chronological split & Balanced Random Forest baseline
│   │   ├── benchmark.py             # 3-model tournament & 3-fold walk-forward temporal CV
│   │   ├── calibrate.py             # Platt & Isotonic calibration + JSON metrics export
│   │   ├── thresholds.py            # Decision threshold sweep & trade-off optimization
│   │   ├── explain.py               # SHAP TreeExplainer global & local narratives
│   │   ├── predict.py               # Multi-model inference engine (calibrated/gbm/baseline)
│   │   ├── prescriptive.py          # ROQ, Haversine lateral transfers & batch district planner
│   │   └── simulation.py            # Vectorized Monte Carlo lead-time & demand surge simulator
│   └── utils/
│       └── config.py                # Paths, defaults, feature schema & risk thresholds
├── models/
│   ├── baseline_rf_model.joblib
│   ├── calibrated_model.joblib      # Isotonic-calibrated RF (Brier -44.65%, ECE -94.08%)
│   ├── gradient_boosting_model.joblib
│   └── model_metadata.json
├── outputs/
│   ├── metrics.json                 # Baseline holdout evaluation
│   ├── model_benchmark.json         # Tournament + walk-forward CV results
│   ├── calibration_results.json     # Exact Brier & ECE metrics
│   ├── threshold_optimization.json  # Operating points & full threshold curve
│   ├── rebalancing_suggestions.json # Exported national lateral transfer plan
│   ├── simulation_summary.json      # High-risk cohort Monte Carlo summary
│   ├── alert_history.json           # Persistent dry-run alert dispatch audit log
│   └── *.png                        # ROC, PR, calibration, threshold, confusion matrix, SHAP plots
├── docs/
│   ├── MILESTONE_100_PERCENT.md     # Complete 100% summary & 50% vs 100% comparison
│   ├── ARCHITECTURE.md              # Mermaid system architecture diagram
│   ├── API_REFERENCE.md             # REST API endpoint reference
│   ├── MILESTONE_50_PERCENT.md      # Preserved 50% milestone report
│   └── REVIEW_30_PERCENT.md         # Preserved 30% milestone report
├── tests/                           # 32 automated unit, API & smoke tests
├── .github/workflows/ci.yml         # GitHub Actions CI pipeline
├── Dockerfile                       # Container image definition
├── docker-compose.yml               # Dual-service deployment (Streamlit + FastAPI)
├── run_pipeline.py                  # 9-step orchestrator (supports --fast mode)
├── FINAL_100_PERCENT_CHECKLIST.md   # Complete verification checklist
└── requirements.txt
```

---

## 3. Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all 32 automated tests
pytest tests/ -v

# 3. Refresh analytics & exports using existing models (~18s)
python run_pipeline.py --fast

# 4. Launch the 7-view Streamlit dashboard
streamlit run dashboard/app.py

# 5. Launch the FastAPI REST API (Swagger UI at http://localhost:8000/docs)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Or run both services via Docker Compose
docker compose up --build
```

---

## 4. Verified Performance Highlights (2023 Chronological Holdout — 92,406 Samples)

| Algorithm | Recall | Precision | F1-Score | ROC-AUC | PR-AUC | Brier |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **HistGradientBoosting** | 81.64% | **30.49%** | **0.4440** | **0.8069** | **0.4570** | **0.2033** |
| **Random Forest (Balanced)** | **82.23%** | 29.71% | 0.4365 | 0.8028 | 0.4543 | 0.2034 |
| **Logistic Regression (L2)** | 73.62% | 26.76% | 0.3926 | 0.7398 | 0.3356 | 0.2314 |

- **Probability Calibration (Isotonic Regression)**: Brier `0.20335 → 0.11255` (**−44.65%**), ECE `0.28302 → 0.01675` (**−94.08%**).
- **Optimal Threshold (Calibrated Model)**: `0.25` achieves **F1 = 0.4803** (Precision 38.96%, Recall 62.60%, Alert Rate 26.26%).
- **Walk-Forward Temporal CV (3 Folds)**: Random Forest **ROC-AUC 0.7947 ± 0.0057** · HistGBM **F1 0.4271 ± 0.0121**.

---

## 5. Academic Honesty & Disclaimer
- **Authentic Dataset**: Sierra Leone national DHIS2 S2 dataset (Data Dryad DOI: `10.5061/dryad.h9w0vt4tw`, *Nature* 2026).
- **Zero Temporal Leakage**: Strict chronological partitioning and expanding walk-forward CV verified by automated tests.
- **Decision-Support Tool**: Assists authorized healthcare supply-chain managers; does not replace official clinical or national medical store protocols.
