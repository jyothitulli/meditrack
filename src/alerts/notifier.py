"""
MediTrack Multi-Channel Alerting & Notification Engine (100% Milestone)
Generates structured early-warning alerts from model predictions, classifies severity,
deduplicates notifications, builds SMS/Email/Webhook payloads, and writes an audit trail.
Operates in safe dry-run mode by default (no external credentials required).
"""
import sys
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.utils.config import (
    RISK_THRESHOLD_LOW,
    RISK_THRESHOLD_HIGH,
    ALERT_HISTORY_PATH,
)
from src.ml.prescriptive import calculate_reorder_quantity, format_facility_label, safe_days_of_stock


def classify_severity(probability: float, days_of_stock: float) -> str:
    """
    Assigns operational alert severity tier:
    - CRITICAL: stockout probability >= 0.70 or (probability >= 0.50 and days_of_stock <= 14)
    - WARNING:  stockout probability >= 0.50
    - WATCH:    stockout probability >= 0.20
    - OK:       stockout probability < 0.20
    """
    if probability >= 0.70 or (probability >= RISK_THRESHOLD_HIGH and days_of_stock <= 14.0):
        return "CRITICAL"
    if probability >= RISK_THRESHOLD_HIGH:
        return "WARNING"
    if probability >= RISK_THRESHOLD_LOW:
        return "WATCH"
    return "OK"


def _make_alert_id(hf_pk: int, product_id: int, date_str: str, severity: str) -> str:
    raw = f"{hf_pk}:{product_id}:{date_str}:{severity}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12].upper()


def format_sms_message(alert: Dict[str, Any]) -> str:
    """Builds concise <=160-char SMS text for rural facility officers."""
    msg = (
        f"[MediTrack {alert['severity']}] {alert['facility_name']} ({alert['district']}): "
        f"{alert['medicine_name']} risk {alert['stockout_probability']*100:.0f}%, "
        f"{alert['days_of_stock']:.0f}d left. Order {alert['recommended_order_qty']} units."
    )
    return msg[:160]


def format_email_payload(alert: Dict[str, Any], recipient: str = "supplychain@district-health.gov") -> Dict[str, Any]:
    """Builds structured Email payload ready for SMTP/SendGrid dispatch."""
    return {
        "to": recipient,
        "subject": f"[{alert['severity']}] Stock-Out Alert: {alert['medicine_name']} at {alert['facility_name']}",
        "body": (
            f"Alert ID: {alert['alert_id']}\n"
            f"Facility: {alert['facility_name']} (District: {alert['district']})\n"
            f"Medicine: {alert['medicine_name']} (ID: {alert['product_id']})\n"
            f"Severity: {alert['severity']}\n"
            f"Next-Month Stock-Out Risk: {alert['stockout_probability']*100:.1f}%\n"
            f"Current Stock: {alert['current_stock']:,} units ({alert['days_of_stock']:.1f} days of cover)\n"
            f"Recommended Order Quantity: {alert['recommended_order_qty']:,} units "
            f"(includes {alert['safety_stock']:,} units safety stock)\n"
            f"Action: Review inventory and initiate emergency replenishment or intra-district transfer."
        ),
    }


def format_webhook_payload(alert: Dict[str, Any]) -> Dict[str, Any]:
    """Builds JSON webhook payload compatible with Slack/Teams/DHIS2 listeners."""
    return {
        "event": "meditrack.stockout_alert",
        "alert_id": alert["alert_id"],
        "timestamp": alert["generated_at"],
        "severity": alert["severity"],
        "facility": {
            "hf_pk": alert["hf_pk"],
            "name": alert["facility_name"],
            "district": alert["district"],
        },
        "medicine": {
            "product_id": alert["product_id"],
            "name": alert["medicine_name"],
        },
        "metrics": {
            "stockout_probability": alert["stockout_probability"],
            "current_stock": alert["current_stock"],
            "days_of_stock": alert["days_of_stock"],
            "recommended_order_qty": alert["recommended_order_qty"],
            "safety_stock": alert["safety_stock"],
        },
    }


def generate_alerts(
    predictions_df: pd.DataFrame,
    min_severity: str = "WARNING",
    district: Optional[str] = None,
    max_alerts: int = 100
) -> List[Dict[str, Any]]:
    """
    Converts a predictions snapshot DataFrame into prioritized, deduplicated alerts.
    """
    severity_rank = {"CRITICAL": 0, "WARNING": 1, "WATCH": 2, "OK": 3}
    min_rank = severity_rank.get(min_severity.upper(), 1)

    df = predictions_df.copy()
    if district is not None:
        df = df[df["district"] == district]

    prob_col = "stockout_probability" if "stockout_probability" in df.columns else "predicted_risk"
    if prob_col not in df.columns:
        raise ValueError("predictions_df must include 'stockout_probability' or 'predicted_risk'.")

    now_iso = datetime.now(timezone.utc).isoformat()
    date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    seen_ids = set()
    alerts = []
    for _, row in df.sort_values(prob_col, ascending=False).iterrows():
        prob = float(row[prob_col])
        stock = max(0.0, float(row.get("current_stock", 0.0)))
        monthly_c = float(row.get("consumption_roll3_mean", row.get("current_consumption", 0.0)))
        cons_std = float(row.get("consumption_roll3_std", 0.0))
        days_left = safe_days_of_stock(stock, monthly_c)

        severity = classify_severity(prob, days_left)
        if severity_rank[severity] > min_rank:
            continue

        hf_pk = int(row["hf_pk"])
        prod_id = int(row["productID"])
        alert_id = _make_alert_id(hf_pk, prod_id, date_tag, severity)
        if alert_id in seen_ids:
            continue
        seen_ids.add(alert_id)

        roq_info = calculate_reorder_quantity(stock, monthly_c, cons_std)
        alert = {
            "alert_id": alert_id,
            "generated_at": now_iso,
            "severity": severity,
            "hf_pk": hf_pk,
            "facility_name": format_facility_label(row),
            "district": str(row.get("district", "Unknown")),
            "product_id": prod_id,
            "medicine_name": str(row.get("name1", f"Product #{prod_id}")),
            "stockout_probability": round(prob, 4),
            "current_stock": int(stock),
            "days_of_stock": days_left,
            "recommended_order_qty": roq_info["recommended_order_qty"],
            "safety_stock": roq_info["safety_stock"],
        }
        alert["sms_preview"] = format_sms_message(alert)
        alert["email_preview"] = format_email_payload(alert)
        alert["webhook_payload"] = format_webhook_payload(alert)
        alerts.append(alert)

        if len(alerts) >= max_alerts:
            break

    alerts.sort(key=lambda a: (severity_rank[a["severity"]], -a["stockout_probability"]))
    return alerts


def dispatch_alerts(
    alerts: List[Dict[str, Any]],
    channel: str = "dry_run",
    audit_path: Path = ALERT_HISTORY_PATH
) -> Dict[str, Any]:
    """
    Records dispatched alerts to the persistent JSON audit log.
    Supports 'dry_run' (safe default), 'sms', 'email', and 'webhook' simulation modes.
    """
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if audit_path.exists():
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    history = loaded
        except json.JSONDecodeError:
            history = []

    existing_ids = {item.get("alert_id") for item in history}
    new_dispatches = []
    ts = datetime.now(timezone.utc).isoformat()
    for alert in alerts:
        if alert["alert_id"] in existing_ids:
            continue
        record = {
            "alert_id": alert["alert_id"],
            "dispatched_at": ts,
            "channel": channel,
            "status": "LOGGED_DRY_RUN" if channel == "dry_run" else f"QUEUED_{channel.upper()}",
            "severity": alert["severity"],
            "district": alert["district"],
            "facility_name": alert["facility_name"],
            "medicine_name": alert["medicine_name"],
            "stockout_probability": alert["stockout_probability"],
            "recommended_order_qty": alert["recommended_order_qty"],
            "sms_preview": alert["sms_preview"],
        }
        history.append(record)
        new_dispatches.append(record)
        existing_ids.add(alert["alert_id"])

    # Keep latest 500 records
    history = history[-500:]
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    return {
        "channel": channel,
        "requested_count": len(alerts),
        "dispatched_count": len(new_dispatches),
        "skipped_duplicates": len(alerts) - len(new_dispatches),
        "total_audit_records": len(history),
        "audit_file": str(audit_path),
    }


def load_alert_history(audit_path: Path = ALERT_HISTORY_PATH) -> List[Dict[str, Any]]:
    if not audit_path.exists():
        return []
    try:
        with open(audit_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []
