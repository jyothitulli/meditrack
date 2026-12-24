"""
Unit tests for Decision Threshold Optimization (100% Milestone).
"""
import numpy as np
from src.ml.thresholds import sweep_thresholds, select_operating_points


def test_sweep_thresholds_columns_and_bounds():
    y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.25, 0.35, 0.45, 0.55, 0.75, 0.8, 0.9])
    df = sweep_thresholds(y_true, y_prob, thresholds=np.array([0.2, 0.5, 0.8]))

    expected_cols = {
        "threshold", "precision", "recall", "f1_score", "specificity",
        "alert_rate", "true_positives", "false_positives", "false_negatives", "true_negatives"
    }
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == 3
    # Higher threshold must have non-increasing recall
    assert df.iloc[0]["recall"] >= df.iloc[1]["recall"] >= df.iloc[2]["recall"]
    # Confusion matrix sums must match sample size
    for _, row in df.iterrows():
        assert row["true_positives"] + row["false_positives"] + row["false_negatives"] + row["true_negatives"] == len(y_true)


def test_select_operating_points():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    df = sweep_thresholds(y_true, y_prob)
    ops = select_operating_points(df, min_high_recall=0.80)

    assert "f1_optimal" in ops
    assert "high_recall_screening" in ops
    assert "cost_sensitive_5to1" in ops
    assert ops["f1_optimal"]["f1_score"] == 1.0
    assert ops["high_recall_screening"]["recall"] >= 0.80
