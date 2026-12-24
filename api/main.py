"""
MediTrack Production REST API (FastAPI) - 100% Milestone
Exposes stock-out risk prediction, reorder optimization, geospatial district rebalancing,
Monte Carlo lead-time stress-testing, and multi-channel alert dispatch endpoints
for integration with Hospital Information Systems (HIS) and DHIS2 workflows.
"""
import sys
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    ReorderRequest,
    RebalanceRequest,
    SimulationRequest,
    AlertGenerateRequest,
)
from src.utils.config import (
    FEATURES_PARQUET_PATH,
    FEATURES_DATA_PATH,
    MODEL_SAVE_PATH,
    CALIBRATED_MODEL_PATH,
    GBM_MODEL_PATH,
    METRICS_PATH,
    BENCHMARK_RESULTS_PATH,
    CALIBRATION_RESULTS_PATH,
    THRESHOLD_RESULTS_PATH,
    SIMULATION_SUMMARY_PATH,
    FEATURE_COLUMNS,
    PREDICTION_HORIZON_LABEL,
    RISK_THRESHOLD_LOW,
    RISK_THRESHOLD_HIGH,
)
from src.ml.predict import MediTrackPredictor
from src.ml.prescriptive import (
    calculate_reorder_quantity,
    find_district_rebalancing_transfers,
    generate_district_rebalancing_plan,
)
from src.ml.simulation import simulate_inventory_risk, run_stress_test_scenarios
from src.alerts.notifier import generate_alerts, dispatch_alerts, load_alert_history


app = FastAPI(
    title="MediTrack Early Warning & Prescriptive Supply Chain API",
    description=(
        "Explainable ML API predicting next-month essential medicine stock-outs across "
        "1,091 Sierra Leone public health facilities (S2 DHIS2 dataset), with ROQ calculation, "
        "geospatial lateral rebalancing, Monte Carlo stress testing, and alert dispatch."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=3)
def get_predictor(model_type: str = "calibrated") -> MediTrackPredictor:
    return MediTrackPredictor(model_type=model_type)


@lru_cache(maxsize=1)
def get_latest_snapshot() -> pd.DataFrame:
    if FEATURES_PARQUET_PATH.exists():
        df = pd.read_parquet(FEATURES_PARQUET_PATH)
    elif FEATURES_DATA_PATH.exists():
        df = pd.read_csv(FEATURES_DATA_PATH)
    else:
        raise FileNotFoundError("Engineered feature dataset not found. Run python run_pipeline.py first.")
    df["date"] = pd.to_datetime(df["date"])
    latest = df.sort_values("date").groupby(["hf_pk", "productID"]).last().reset_index()
    predictor = get_predictor("calibrated")
    return predictor.predict_dataframe(latest)


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Service liveness and artifact readiness check."""
    return HealthResponse(
        status="ok",
        models_loaded={
            "baseline_rf": MODEL_SAVE_PATH.exists(),
            "calibrated": CALIBRATED_MODEL_PATH.exists(),
            "gbm": GBM_MODEL_PATH.exists(),
        },
        snapshot_loaded=FEATURES_PARQUET_PATH.exists() or FEATURES_DATA_PATH.exists(),
    )


@app.get("/model-info", tags=["System"])
def model_info():
    """Returns feature schema, horizon, risk thresholds, and model inventory."""
    return {
        "prediction_horizon": PREDICTION_HORIZON_LABEL,
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "risk_thresholds": {
            "low_max": RISK_THRESHOLD_LOW,
            "high_min": RISK_THRESHOLD_HIGH,
        },
        "available_models": {
            "calibrated": CALIBRATED_MODEL_PATH.exists(),
            "gbm": GBM_MODEL_PATH.exists(),
            "baseline": MODEL_SAVE_PATH.exists(),
        },
    }


@app.get("/metrics", tags=["Evaluation"])
def evaluation_metrics():
    """Returns baseline, benchmark tournament, calibration, threshold, and simulation metrics."""
    return {
        "baseline": _read_json_if_exists(METRICS_PATH),
        "benchmark_tournament": _read_json_if_exists(BENCHMARK_RESULTS_PATH),
        "calibration": _read_json_if_exists(CALIBRATION_RESULTS_PATH),
        "threshold_optimization": _read_json_if_exists(THRESHOLD_RESULTS_PATH),
        "portfolio_simulation": _read_json_if_exists(SIMULATION_SUMMARY_PATH),
    }


@app.get("/districts", tags=["Facilities"])
def list_districts():
    """Lists all districts with clinic counts and high-risk medicine alert counts."""
    snap = get_latest_snapshot()
    summary = (
        snap.groupby("district")
        .agg(
            facilities=("hf_pk", "nunique"),
            monitored_pairs=("productID", "count"),
            high_risk_alerts=("risk_level", lambda s: int((s == "HIGH").sum())),
            medium_risk_alerts=("risk_level", lambda s: int((s == "MEDIUM").sum())),
            avg_stockout_prob=("stockout_probability", lambda s: round(float(s.mean()), 4)),
        )
        .reset_index()
        .sort_values("high_risk_alerts", ascending=False)
    )
    return {"count": int(len(summary)), "districts": summary.to_dict(orient="records")}


@app.get("/facilities", tags=["Facilities"])
def list_facilities(
    district: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=1200),
):
    """Lists monitored health facilities with GPS coordinates and risk summary."""
    snap = get_latest_snapshot()
    if district:
        snap = snap[snap["district"] == district]
    facs = (
        snap.groupby(["hf_pk", "facility_type", "district", "lat", "long"])
        .agg(
            medicines_monitored=("productID", "count"),
            high_risk_count=("risk_level", lambda s: int((s == "HIGH").sum())),
            medium_risk_count=("risk_level", lambda s: int((s == "MEDIUM").sum())),
        )
        .reset_index()
        .sort_values("high_risk_count", ascending=False)
        .head(limit)
    )
    return {"count": int(len(facs)), "facilities": facs.to_dict(orient="records")}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(req: PredictionRequest):
    """Scores a single facility-medicine feature vector and returns risk + recommended reorder qty."""
    try:
        predictor = get_predictor(req.model_type)
        result = predictor.predict_single_instance(req.model_dump())
        return PredictionResponse(model_type=req.model_type, **result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/batch", tags=["Inference"])
def predict_batch(req: BatchPredictionRequest):
    """Scores up to 500 facility-medicine records in a single batch call."""
    try:
        predictor = get_predictor(req.model_type)
        results = [
            {"model_type": req.model_type, **predictor.predict_single_instance(item.model_dump())}
            for item in req.items
        ]
        return {"count": len(results), "predictions": results}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/reorder", tags=["Prescriptive"])
def reorder_recommendation(req: ReorderRequest):
    """Calculates Order-Up-To Level, Safety Stock, and Recommended Order Quantity (ROQ)."""
    return calculate_reorder_quantity(
        current_stock=req.current_stock,
        monthly_consumption=req.monthly_consumption,
        consumption_std=req.consumption_std,
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        service_level_z=req.service_level_z,
    )


@app.post("/rebalance", tags=["Prescriptive"])
def rebalance_recommendations(req: RebalanceRequest):
    """
    Finds distance-aware lateral transfer donors for a specific facility+product,
    or generates a non-double-counting district-wide batch rebalancing plan.
    """
    snap = get_latest_snapshot()
    if req.target_hf_pk is not None and req.target_product_id is not None:
        transfers = find_district_rebalancing_transfers(
            snapshot_df=snap,
            target_hf_pk=req.target_hf_pk,
            target_product_id=req.target_product_id,
            min_surplus_days=req.min_surplus_days,
            reserve_days_buffer=req.reserve_days_buffer,
            max_distance_km=req.max_distance_km,
        )
        return {
            "mode": "single_facility",
            "target_hf_pk": req.target_hf_pk,
            "target_product_id": req.target_product_id,
            "candidate_count": len(transfers),
            "transfers": transfers,
        }
    plan = generate_district_rebalancing_plan(
        snapshot_df=snap,
        district=req.district,
        min_surplus_days=req.min_surplus_days,
        reserve_days_buffer=req.reserve_days_buffer,
        max_transfers=req.max_transfers,
    )
    return {"mode": "batch_plan", **plan}


@app.post("/simulate", tags=["Simulation"])
def simulate_stock_risk(req: SimulationRequest):
    """Runs Monte Carlo demand & lead-time uncertainty simulation plus 4 stress-test scenarios."""
    custom = simulate_inventory_risk(
        current_stock=req.current_stock,
        monthly_consumption=req.monthly_consumption,
        consumption_std=req.consumption_std,
        horizon_days=req.horizon_days,
        lead_time_mean_days=req.lead_time_mean_days,
        lead_time_std_days=req.lead_time_std_days,
        incoming_order_qty=req.incoming_order_qty,
        demand_surge_multiplier=req.demand_surge_multiplier,
        n_simulations=req.n_simulations,
    )
    scenarios = run_stress_test_scenarios(
        current_stock=req.current_stock,
        monthly_consumption=req.monthly_consumption,
        consumption_std=req.consumption_std,
        incoming_order_qty=req.incoming_order_qty,
        n_simulations=min(req.n_simulations, 500),
    )
    return {
        "custom_simulation": custom,
        "stress_scenarios": {
            k: {
                "stockout_probability": v["stockout_probability"],
                "expected_unmet_demand": v["expected_unmet_demand"],
                "median_days_to_stockout": v["median_days_to_stockout"],
                "recommended_resilient_order_qty": v["recommended_resilient_order_qty"],
            }
            for k, v in scenarios.items()
        },
    }


@app.post("/alerts/generate", tags=["Alerts"])
def generate_and_optionally_dispatch_alerts(req: AlertGenerateRequest):
    """Generates prioritized stock-out alerts with SMS/Email/Webhook previews."""
    snap = get_latest_snapshot()
    alerts = generate_alerts(
        predictions_df=snap,
        min_severity=req.min_severity,
        district=req.district,
        max_alerts=req.max_alerts,
    )
    dispatch_summary = None
    if req.dispatch_channel is not None:
        dispatch_summary = dispatch_alerts(alerts, channel=req.dispatch_channel)
    return {
        "count": len(alerts),
        "dispatch_summary": dispatch_summary,
        "alerts": alerts,
    }


@app.get("/alerts/history", tags=["Alerts"])
def get_alert_history(limit: int = Query(default=100, ge=1, le=500)):
    """Returns persisted alert dispatch audit log entries."""
    history = load_alert_history()
    return {"total_records": len(history), "history": history[-limit:][::-1]}
