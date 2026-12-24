"""
MediTrack Master Pipeline Orchestrator (100% Milestone)
Executes the complete end-to-end ML, calibration, thresholding, prescriptive rebalancing,
Monte Carlo simulation, explainability, and alerting pipeline.

Usage:
    python run_pipeline.py          # Full end-to-end rebuild (requires raw S2 CSV)
    python run_pipeline.py --fast   # Re-run analytics/outputs using existing processed parquet & models
"""
import argparse
import sys
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.config import (
    FEATURES_PARQUET_PATH,
    FEATURES_DATA_PATH,
    MODEL_SAVE_PATH,
    CALIBRATED_MODEL_PATH,
    GBM_MODEL_PATH,
    REBALANCING_SUGGESTIONS_PATH,
    SIMULATION_SUMMARY_PATH,
)
from src.data.preprocess import run_preprocessing
from src.data.feature_engineering import build_feature_dataset
from src.ml.train import run_training
from src.ml.calibrate import run_probability_calibration
from src.ml.benchmark import run_tournament
from src.ml.thresholds import run_threshold_optimization
from src.ml.explain import run_explainability
from src.ml.predict import MediTrackPredictor
from src.ml.prescriptive import generate_district_rebalancing_plan
from src.ml.simulation import export_portfolio_simulation_summary
from src.alerts.notifier import generate_alerts, dispatch_alerts


def _load_features_df() -> pd.DataFrame:
    if FEATURES_PARQUET_PATH.exists():
        return pd.read_parquet(FEATURES_PARQUET_PATH)
    if FEATURES_DATA_PATH.exists():
        return pd.read_csv(FEATURES_DATA_PATH)
    raise FileNotFoundError("Feature dataset not found. Run without --fast first.")


def main():
    parser = argparse.ArgumentParser(description="MediTrack 100% End-to-End Pipeline")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Reuse existing engineered parquet and trained models to refresh analytics & exports.",
    )
    args = parser.parse_args()

    print("=" * 84)
    print("MEDITRACK v1.0 - COMPLETE 100% MILESTONE PIPELINE ORCHESTRATOR")
    print("=" * 84)
    start_time = time.time()

    if not args.fast:
        print("\n[STEP 1/9] Ingesting & Validating S2 DHIS2 Longitudinal Dataset...")
        run_preprocessing()

        print("\n[STEP 2/9] Engineering v2 Temporal Features & Forward Targets...")
        features_df = build_feature_dataset()

        print("\n[STEP 3/9] Training Balanced Random Forest Baseline...")
        run_training()

        print("\n[STEP 4/9] Running Probability Calibration (Platt & Isotonic)...")
        cal_results = run_probability_calibration(features_df=features_df)

        print("\n[STEP 5/9] Executing Multi-Model Tournament & Walk-Forward CV...")
        benchmark_results = run_tournament()

        print("\n[STEP 6/9] Generating Global & Local SHAP Explainability...")
        run_explainability()
    else:
        print("\n[FAST MODE] Loading existing features parquet & trained models...")
        features_df = _load_features_df()
        cal_results = None
        benchmark_results = None
        if not (MODEL_SAVE_PATH.exists() and CALIBRATED_MODEL_PATH.exists() and GBM_MODEL_PATH.exists()):
            raise FileNotFoundError("Trained model artifacts missing. Run without --fast first.")

    print("\n[STEP 7/9] Optimizing Decision Thresholds on Chronological Holdout...")
    thr_results = run_threshold_optimization(features_df=features_df)

    print("\n[STEP 8/9] Generating Active Snapshot Predictions & Geospatial Rebalancing Plan...")
    features_df["date"] = pd.to_datetime(features_df["date"])
    latest_rows = features_df.sort_values("date").groupby(["hf_pk", "productID"]).last().reset_index()
    predictor = MediTrackPredictor(model_type="calibrated")
    latest_preds = predictor.predict_dataframe(latest_rows)

    plan = generate_district_rebalancing_plan(
        snapshot_df=latest_preds,
        district=None,
        min_surplus_days=45.0,
        reserve_days_buffer=30.0,
        max_transfers=100,
        save_path=REBALANCING_SUGGESTIONS_PATH,
    )

    print("\n[STEP 9/9] Running Portfolio Monte Carlo Stress-Test & Dry-Run Alert Dispatch...")
    sim_summary = export_portfolio_simulation_summary(
        latest_preds.sort_values("stockout_probability", ascending=False),
        sample_size=200,
        save_path=SIMULATION_SUMMARY_PATH,
    )
    alerts = generate_alerts(latest_preds, min_severity="CRITICAL", max_alerts=25)
    dispatch_summary = dispatch_alerts(alerts, channel="dry_run")

    elapsed = time.time() - start_time

    print("\n" + "=" * 84)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {elapsed:.2f}s")
    print("=" * 84)
    print(f"  * Active Facility-Medicine Pairs: {len(latest_preds):,}")
    print(f"  * High-Risk Alerts (>=0.50):      {(latest_preds['risk_level'] == 'HIGH').sum():,}")
    print(f"  * Medium-Risk Warnings:           {(latest_preds['risk_level'] == 'MEDIUM').sum():,}")
    print(f"  * Low-Risk Adequate Stock:        {(latest_preds['risk_level'] == 'LOW').sum():,}")
    print(f"  * F1-Optimal Threshold:           {thr_results['operating_points']['f1_optimal']['threshold']:.2f} "
          f"(F1={thr_results['operating_points']['f1_optimal']['f1_score']:.4f})")
    print(f"  * Lateral Transfers Matched:      {plan['matched_transfers']} ({plan['total_units_rebalanced']:,} units)")
    print(f"  * Avg Transfer Distance:          {plan['average_transfer_distance_km']} km")
    print(f"  * Portfolio MC Baseline Risk:     {sim_summary['mean_baseline_stockout_prob']*100:.1f}% "
          f"-> Compound Crisis: {sim_summary['mean_compound_stockout_prob']*100:.1f}%")
    print(f"  * Dry-Run Alerts Logged:          {dispatch_summary['dispatched_count']} new "
          f"({dispatch_summary['skipped_duplicates']} skipped)")
    if cal_results:
        print(f"  * Best Calibrator:                {cal_results['best_method']} "
              f"(Brier={cal_results['best_brier']:.4f}, ECE={cal_results['best_ece']:.4f})")
    if benchmark_results:
        print("  * Tournament ROC-AUC:")
        for name, m in benchmark_results["tournament_holdout_test"].items():
            print(f"      - {name:<26}: {m['roc_auc']:.4f} (PR-AUC={m['pr_auc']:.4f})")
    print("=" * 84)


if __name__ == "__main__":
    main()
