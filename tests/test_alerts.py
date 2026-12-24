"""
Unit tests for Multi-Channel Alerting & Notification Engine (100% Milestone).
"""
import pandas as pd
from src.alerts.notifier import (
    classify_severity,
    generate_alerts,
    dispatch_alerts,
    load_alert_history,
)


def test_classify_severity_tiers():
    assert classify_severity(0.80, 30.0) == "CRITICAL"
    assert classify_severity(0.55, 10.0) == "CRITICAL"
    assert classify_severity(0.55, 25.0) == "WARNING"
    assert classify_severity(0.30, 20.0) == "WATCH"
    assert classify_severity(0.10, 60.0) == "OK"


def test_generate_and_dispatch_alerts_dedup(tmp_path):
    preds_df = pd.DataFrame([
        {
            "hf_pk": 1,
            "facility_type": "MCHP",
            "district": "Kenema",
            "productID": 101,
            "name1": "Oxytocin 10IU",
            "current_stock": 5.0,
            "consumption_roll3_mean": 90.0,
            "consumption_roll3_std": 15.0,
            "stockout_probability": 0.88,
        },
        {
            "hf_pk": 2,
            "facility_type": "CHC",
            "district": "Bo",
            "productID": 102,
            "name1": "Paracetamol 500mg",
            "current_stock": 500.0,
            "consumption_roll3_mean": 60.0,
            "consumption_roll3_std": 10.0,
            "stockout_probability": 0.08,
        },
    ])

    alerts = generate_alerts(preds_df, min_severity="WARNING")
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["severity"] == "CRITICAL"
    assert len(alert["sms_preview"]) <= 160
    assert "subject" in alert["email_preview"]
    assert alert["webhook_payload"]["event"] == "meditrack.stockout_alert"

    audit_file = tmp_path / "alert_history.json"
    first = dispatch_alerts(alerts, channel="dry_run", audit_path=audit_file)
    assert first["dispatched_count"] == 1
    assert first["skipped_duplicates"] == 0

    second = dispatch_alerts(alerts, channel="dry_run", audit_path=audit_file)
    assert second["dispatched_count"] == 0
    assert second["skipped_duplicates"] == 1

    history = load_alert_history(audit_path=audit_file)
    assert len(history) == 1
