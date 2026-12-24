"""
MediTrack Decision Threshold Optimization Module (100% Milestone)
Evaluates precision, recall, F1-score, specificity, and alert volume across probability
thresholds on the chronological holdout test set to recommend clinically grounded cutoffs.
"""
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.utils.config import (
    FEATURES_PARQUET_PATH,
    FEATURES_DATA_PATH,
    CALIBRATED_MODEL_PATH,
    MODEL_SAVE_PATH,
    THRESHOLD_RESULTS_PATH,
    THRESHOLD_PLOT_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.ml.train import perform_chronological_split


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Computes operational classification metrics across candidate probability thresholds.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.91, 0.05), 2)

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n_total = len(y_true)

    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        alert_rate = float((tp + fp) / n_total) if n_total > 0 else 0.0
        rows.append({
            "threshold": float(thr),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "specificity": round(spec, 4),
            "alert_rate": round(alert_rate, 4),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })
    return pd.DataFrame(rows)


def select_operating_points(sweep_df: pd.DataFrame, min_high_recall: float = 0.85) -> Dict[str, Any]:
    """
    Identifies recommended operating thresholds:
    - f1_optimal: Maximizes F1-score.
    - high_recall_screening: Highest precision/threshold maintaining recall >= min_high_recall.
    - cost_sensitive: Minimizes expected cost where FN cost = 5x FP cost.
    """
    best_f1_row = sweep_df.loc[sweep_df["f1_score"].idxmax()].to_dict()

    hr_candidates = sweep_df[sweep_df["recall"] >= min_high_recall]
    if not hr_candidates.empty:
        high_recall_row = hr_candidates.sort_values(
            ["precision", "threshold"], ascending=[False, False]
        ).iloc[0].to_dict()
    else:
        high_recall_row = sweep_df.loc[sweep_df["recall"].idxmax()].to_dict()

    costs = 5.0 * sweep_df["false_negatives"] + 1.0 * sweep_df["false_positives"]
    cost_row = sweep_df.loc[costs.idxmin()].to_dict()
    cost_row["expected_cost_units"] = float(costs.min())

    return {
        "f1_optimal": best_f1_row,
        "high_recall_screening": high_recall_row,
        "cost_sensitive_5to1": cost_row,
    }


def run_threshold_optimization(
    features_df: Optional[pd.DataFrame] = None,
    model_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Runs chronological holdout threshold optimization and saves JSON + trade-off plot.
    """
    if features_df is None:
        if FEATURES_PARQUET_PATH.exists():
            features_df = pd.read_parquet(FEATURES_PARQUET_PATH)
        else:
            features_df = pd.read_csv(FEATURES_DATA_PATH)

    if model_path is None:
        model_path = CALIBRATED_MODEL_PATH if CALIBRATED_MODEL_PATH.exists() else MODEL_SAVE_PATH

    _, test_df, _, _ = perform_chronological_split(features_df)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int).values

    model = joblib.load(model_path)
    y_prob = model.predict_proba(X_test)[:, 1]

    sweep_df = sweep_thresholds(y_test, y_prob)
    operating_points = select_operating_points(sweep_df, min_high_recall=0.80)

    # Save trade-off plot
    plt.figure(figsize=(8, 5))
    plt.plot(sweep_df["threshold"], sweep_df["recall"], "o-", color="#ef4444", label="Recall (Stockout Detection)", linewidth=2)
    plt.plot(sweep_df["threshold"], sweep_df["precision"], "s-", color="#2563eb", label="Precision (Alert Accuracy)", linewidth=2)
    plt.plot(sweep_df["threshold"], sweep_df["f1_score"], "^-", color="#10b981", label="F1-Score", linewidth=2)
    plt.plot(sweep_df["threshold"], sweep_df["alert_rate"], "--", color="#64748b", label="Alert Rate (% Flagged)", linewidth=1.5)

    opt_thr = operating_points["f1_optimal"]["threshold"]
    plt.axvline(opt_thr, color="#10b981", linestyle=":", alpha=0.8, label=f"F1-Optimal Threshold ({opt_thr:.2f})")

    plt.xlabel("Decision Probability Threshold", fontsize=11)
    plt.ylabel("Score / Proportion", fontsize=11)
    plt.title(f"Threshold Trade-Off Analysis ({model_path.name} on 2023 Holdout)", fontsize=12, fontweight="bold")
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    THRESHOLD_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(THRESHOLD_PLOT_PATH, dpi=200)
    plt.close()

    results = {
        "model_file": model_path.name,
        "test_samples": int(len(y_test)),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "operating_points": operating_points,
        "curve": sweep_df.to_dict(orient="records"),
    }
    with open(THRESHOLD_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"[THRESHOLD] Saved optimization results to: {THRESHOLD_RESULTS_PATH}")
    print(f"[THRESHOLD] Saved trade-off plot to: {THRESHOLD_PLOT_PATH}")
    return results


if __name__ == "__main__":
    run_threshold_optimization()
