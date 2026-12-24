"""
MediTrack Configuration Module (S2 Dataset)
Contains project paths, feature lists, target definitions, risk thresholds, and metadata.
"""
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_S2_PATH = DATA_DIR / "s2_raw" / "S2_Dhis2Data.csv"
FACILITY_METADATA_PATH = DATA_DIR / "s2_raw" / "S1.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "processed_inventory.csv"
FEATURES_DATA_PATH = DATA_DIR / "processed" / "features_dataset.csv"
FEATURES_PARQUET_PATH = DATA_DIR / "processed" / "features_dataset.parquet"
FEATURES_GZ_PATH = DATA_DIR / "processed" / "features_dataset.csv.gz"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_SAVE_PATH = MODELS_DIR / "baseline_rf_model.joblib"
CALIBRATED_MODEL_PATH = MODELS_DIR / "calibrated_model.joblib"
GBM_MODEL_PATH = MODELS_DIR / "gradient_boosting_model.joblib"
METADATA_SAVE_PATH = MODELS_DIR / "model_metadata.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EXPLAINABILITY_DIR = OUTPUTS_DIR / "explainability"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
EVALUATION_REPORT_PATH = OUTPUTS_DIR / "evaluation_report.txt"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
BENCHMARK_RESULTS_PATH = OUTPUTS_DIR / "model_benchmark.json"
BENCHMARK_REPORT_PATH = OUTPUTS_DIR / "model_benchmark_report.txt"
CALIBRATION_CURVE_PATH = OUTPUTS_DIR / "calibration_curve.png"
CALIBRATION_RESULTS_PATH = OUTPUTS_DIR / "calibration_results.json"
THRESHOLD_RESULTS_PATH = OUTPUTS_DIR / "threshold_optimization.json"
THRESHOLD_PLOT_PATH = OUTPUTS_DIR / "threshold_tradeoff.png"
ROC_COMPARISON_PATH = OUTPUTS_DIR / "roc_comparison.png"
PR_COMPARISON_PATH = OUTPUTS_DIR / "pr_comparison.png"
REBALANCING_SUGGESTIONS_PATH = OUTPUTS_DIR / "rebalancing_suggestions.json"
SIMULATION_SUMMARY_PATH = OUTPUTS_DIR / "simulation_summary.json"
ALERT_HISTORY_PATH = OUTPUTS_DIR / "alert_history.json"

# Operational Defaults (100% Milestone)
DEFAULT_LEAD_TIME_DAYS = 14
DEFAULT_REVIEW_PERIOD_DAYS = 30
DEFAULT_SERVICE_LEVEL_Z = 1.65  # 95% cycle service level
MAX_DISPLAY_DAYS_OF_STOCK = 365.0  # Cap runaway days when monthly demand is zero
DATASET_DISTRICTS_COUNT = 16
DATASET_FACILITIES_COUNT = 1091
DATASET_PRODUCTS_COUNT = 36

# Reproducibility
RANDOM_SEED = 42

# Prediction Horizon & Chronological Cutoff
PREDICTION_HORIZON_LABEL = "Next Monthly Reporting Cycle (1 Month)"
TRAIN_SPLIT_RATIO = 0.80

# Feature Names (Strictly Historical t <= T, v2 Feature Set)
FEATURE_COLUMNS = [
    "current_stock",
    "open_balance",
    "current_consumption",
    "current_received",
    "current_stockout",
    "consumption_roll3_mean",
    "consumption_roll6_mean",
    "consumption_roll3_std",
    "stock_change_1m",
    "stock_to_consumption_ratio",
    "estimated_days_of_stock",
    "historical_stockout_rate",
    "facility_type_encoded",
    "district_encoded",
    # Advanced 50% Milestone Features (Seasonality, Surge, Acceleration)
    "is_rainy_season",
    "sin_month",
    "cos_month",
    "consumption_surge_ratio",
    "stockout_acceleration"
]

TARGET_COLUMN = "is_stockout_next_month"

# Prototype Risk Thresholds (Aligned to S2 empirical stockout base rate ~13.55%)
# Low: < 0.20, Medium: 0.20 - 0.50, High: >= 0.50
RISK_THRESHOLD_LOW = 0.20
RISK_THRESHOLD_HIGH = 0.50

def get_risk_level(probability: float) -> str:
    """
    Categorizes predicted stock-out probability into Prototype Risk Levels.
    
    Args:
        probability: Float in [0.0, 1.0] representing predicted stockout probability.
        
    Returns:
        Risk label: 'LOW', 'MEDIUM', or 'HIGH'.
    """
    if probability < RISK_THRESHOLD_LOW:
        return "LOW"
    elif probability < RISK_THRESHOLD_HIGH:
        return "MEDIUM"
    else:
        return "HIGH"
