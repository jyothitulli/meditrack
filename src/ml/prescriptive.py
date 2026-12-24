"""
MediTrack Prescriptive Decision Support Engine (100% Milestone)
Translates predictive stockout risk probabilities into actionable clinical recommendations:
1. Recommended Order Quantities (ROQ) based on Lead Time, Safety Stock, and Consumption Velocity.
2. Geospatial Distance-Aware Intra-District Lateral Stock Transfer Rebalancing (Haversine km).
3. District-Wide Batch Rebalancing Plan Optimizer with safety buffers & export support.
"""
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.utils.config import (
    RISK_THRESHOLD_LOW,
    RISK_THRESHOLD_HIGH,
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_REVIEW_PERIOD_DAYS,
    DEFAULT_SERVICE_LEVEL_Z,
    MAX_DISPLAY_DAYS_OF_STOCK,
    REBALANCING_SUGGESTIONS_PATH,
)


def haversine_distance_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float
) -> Optional[float]:
    """
    Computes great-circle distance in kilometers between two GPS coordinates.
    Returns None if any coordinate is missing or non-finite.
    """
    try:
        vals = [float(lat1), float(lon1), float(lat2), float(lon2)]
        if not all(np.isfinite(vals)):
            return None
        la1, lo1, la2, lo2 = map(np.radians, vals)
        dlat = la2 - la1
        dlon = lo2 - lo1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2.0) ** 2
        c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        return round(float(6371.0 * c), 2)
    except (TypeError, ValueError):
        return None


def safe_days_of_stock(current_stock: float, monthly_consumption: float, cap: float = MAX_DISPLAY_DAYS_OF_STOCK) -> float:
    """
    Computes estimated days of stock coverage, capped to prevent runaway values when demand is zero.
    """
    stock = max(0.0, float(current_stock))
    daily_c = max(0.0, float(monthly_consumption)) / 30.0
    if daily_c <= 1e-6:
        return round(cap if stock > 0 else 0.0, 1)
    return round(float(min(stock / daily_c, cap)), 1)


def format_facility_label(row: Any) -> str:
    """
    Produces a consistent human-readable facility name using available schema columns.
    """
    hf_pk = row.get("hf_pk", "UNKNOWN")
    if "name2" in row and pd.notna(row.get("name2")):
        return str(row["name2"])
    fac_type = row.get("facility_type", "Facility")
    return f"Facility #{hf_pk} ({fac_type})"


def calculate_reorder_quantity(
    current_stock: float,
    monthly_consumption: float,
    consumption_std: float = 0.0,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    review_period_days: int = DEFAULT_REVIEW_PERIOD_DAYS,
    service_level_z: float = DEFAULT_SERVICE_LEVEL_Z
) -> Dict[str, Any]:
    """
    Computes standard healthcare replenishment Order-Up-To Level (OUL) and Recommended Order Quantity (ROQ).

    Formula:
        Daily Demand (D) = monthly_consumption / 30.0
        Safety Stock (SS) = max(7 * D, Z * (consumption_std / sqrt(30)) * sqrt(lead_time_days))
        Order-Up-To Level (OUL) = (lead_time_days + review_period_days) * D + SS
        ROQ = max(0, OUL - current_stock)
    """
    stock = max(0.0, float(current_stock))
    daily_consumption = max(0.0, float(monthly_consumption)) / 30.0
    daily_std = max(0.0, float(consumption_std)) / np.sqrt(30.0)

    # Safety stock for target service level (default 95% -> Z=1.65)
    safety_stock = service_level_z * daily_std * np.sqrt(max(1, lead_time_days))
    # Minimum buffer: at least 7 days of average demand
    safety_stock = max(safety_stock, 7.0 * daily_consumption)

    order_up_to_level = (lead_time_days + review_period_days) * daily_consumption + safety_stock
    roq = max(0.0, order_up_to_level - stock)

    days_of_stock = safe_days_of_stock(stock, monthly_consumption)

    return {
        "daily_consumption": round(daily_consumption, 2),
        "safety_stock": int(np.ceil(safety_stock)),
        "order_up_to_level": int(np.ceil(order_up_to_level)),
        "recommended_order_qty": int(np.ceil(roq)),
        "estimated_days_of_stock": days_of_stock,
        "lead_time_days": int(lead_time_days),
        "review_period_days": int(review_period_days),
        "service_level_z": float(service_level_z),
    }


def _get_risk_column(df: pd.DataFrame) -> Optional[str]:
    """Returns whichever predicted risk probability column exists in df."""
    if "stockout_probability" in df.columns:
        return "stockout_probability"
    if "predicted_risk" in df.columns:
        return "predicted_risk"
    return None


def find_district_rebalancing_transfers(
    snapshot_df: pd.DataFrame,
    target_hf_pk: int,
    target_product_id: int,
    min_surplus_days: float = 60.0,
    reserve_days_buffer: float = 30.0,
    max_distance_km: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Identifies candidate donor health facilities within the same district that have surplus stock
    for the specified medicine to perform an emergency intra-district lateral transfer.
    Ranks donors by proximity (Haversine km when lat/long available) and surplus coverage.
    """
    recip = snapshot_df[
        (snapshot_df["hf_pk"] == target_hf_pk) &
        (snapshot_df["productID"] == target_product_id)
    ]
    if recip.empty:
        return []

    recip_row = recip.iloc[0]
    district = recip_row.get("district", None)
    recip_stock = max(0.0, float(recip_row.get("current_stock", 0.0)))
    recip_monthly_c = float(recip_row.get("consumption_roll3_mean", recip_row.get("current_consumption", 10.0)))
    if not np.isfinite(recip_monthly_c) or recip_monthly_c <= 0:
        recip_monthly_c = max(0.0, float(recip_row.get("current_consumption", 10.0)))
    recip_daily_c = max(0.1, recip_monthly_c / 30.0)
    recip_lat = recip_row.get("lat", np.nan)
    recip_lon = recip_row.get("long", np.nan)

    # Recipient deficit to reach 30 days of stock
    needed_qty = max(0.0, (30.0 * recip_daily_c) - recip_stock)
    if needed_qty <= 0:
        return []

    # Candidate donors: same district, same medicine, different facility
    candidates = snapshot_df[
        (snapshot_df["district"] == district) &
        (snapshot_df["productID"] == target_product_id) &
        (snapshot_df["hf_pk"] != target_hf_pk) &
        (snapshot_df["estimated_days_of_stock"] >= min_surplus_days)
    ].copy()

    if candidates.empty:
        return []

    # Exclude donors that have elevated stockout risk (checks stockout_probability or predicted_risk)
    risk_col = _get_risk_column(candidates)
    if risk_col is not None:
        candidates = candidates[candidates[risk_col] < RISK_THRESHOLD_LOW]

    if candidates.empty:
        return []

    transfers = []
    for _, donor in candidates.iterrows():
        donor_stock = max(0.0, float(donor.get("current_stock", 0.0)))
        donor_monthly_c = float(donor.get("consumption_roll3_mean", donor.get("current_consumption", 10.0)))
        if not np.isfinite(donor_monthly_c) or donor_monthly_c <= 0:
            donor_monthly_c = max(0.0, float(donor.get("current_consumption", 0.0)))
        donor_daily_c = max(0.1, donor_monthly_c / 30.0)

        dist_km = haversine_distance_km(
            recip_lat, recip_lon,
            donor.get("lat", np.nan), donor.get("long", np.nan)
        )
        if max_distance_km is not None and dist_km is not None and dist_km > max_distance_km:
            continue

        # Safe surplus donor can spare without dropping below reserve buffer
        donor_reserve = reserve_days_buffer * donor_daily_c
        spare_capacity = max(0.0, donor_stock - donor_reserve)

        if spare_capacity >= 5.0:
            suggested_transfer = int(min(needed_qty, spare_capacity))
            if suggested_transfer <= 0:
                continue
            donor_days_capped = safe_days_of_stock(donor_stock, donor_monthly_c)
            donor_post_days = safe_days_of_stock(donor_stock - suggested_transfer, donor_monthly_c)
            recip_post_days = safe_days_of_stock(recip_stock + suggested_transfer, recip_monthly_c)
            donor_risk = float(donor[risk_col]) if risk_col is not None else 0.0

            # Priority score: lower distance is better, higher surplus buffer is better
            dist_penalty = dist_km if dist_km is not None else 50.0
            score = round(donor_days_capped - (1.5 * dist_penalty) - (50.0 * donor_risk), 2)

            transfers.append({
                "donor_hf_pk": int(donor["hf_pk"]),
                "donor_facility_name": format_facility_label(donor),
                "donor_district": str(district),
                "donor_lat": float(donor["lat"]) if "lat" in donor and pd.notna(donor["lat"]) else None,
                "donor_long": float(donor["long"]) if "long" in donor and pd.notna(donor["long"]) else None,
                "distance_km": dist_km,
                "donor_current_stock": int(donor_stock),
                "donor_days_of_stock": donor_days_capped,
                "donor_risk_prob": round(donor_risk, 4),
                "suggested_transfer_qty": suggested_transfer,
                "donor_post_transfer_days": donor_post_days,
                "recipient_post_transfer_days": recip_post_days,
                "priority_score": score,
            })

    # Sort candidates by composite score (closest + safest surplus first)
    transfers.sort(
        key=lambda x: (
            x["distance_km"] if x["distance_km"] is not None else 1e6,
            -x["donor_days_of_stock"]
        )
    )
    return transfers


def generate_district_rebalancing_plan(
    snapshot_df: pd.DataFrame,
    district: Optional[str] = None,
    min_surplus_days: float = 45.0,
    reserve_days_buffer: float = 30.0,
    max_transfers: int = 50,
    save_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Generates a non-double-counting greedy lateral transfer plan across a district (or nationally).
    Tracks remaining donor spare capacity so no clinic is over-allocated across recipients.
    """
    work_df = snapshot_df.copy()
    if district is not None:
        work_df = work_df[work_df["district"] == district].copy()

    risk_col = _get_risk_column(work_df)
    if risk_col is None:
        raise ValueError("snapshot_df must contain 'stockout_probability' or 'predicted_risk'.")

    deficits = work_df[work_df[risk_col] >= RISK_THRESHOLD_HIGH].sort_values(risk_col, ascending=False)
    # Track dynamic stock balances during greedy allocation
    stock_ledger = work_df.set_index(["hf_pk", "productID"])["current_stock"].to_dict()

    plan_transfers = []
    for _, recip in deficits.iterrows():
        if len(plan_transfers) >= max_transfers:
            break
        target_hf = int(recip["hf_pk"])
        target_prod = int(recip["productID"])

        # Refresh current_stock view with remaining donor balances
        candidates = find_district_rebalancing_transfers(
            snapshot_df=work_df[work_df["productID"] == target_prod].assign(
                current_stock=lambda d: [
                    stock_ledger.get((int(h), int(p)), 0.0)
                    for h, p in zip(d["hf_pk"], d["productID"])
                ]
            ),
            target_hf_pk=target_hf,
            target_product_id=target_prod,
            min_surplus_days=min_surplus_days,
            reserve_days_buffer=reserve_days_buffer,
        )
        if not candidates:
            continue

        best = candidates[0]
        qty = best["suggested_transfer_qty"]
        donor_key = (best["donor_hf_pk"], target_prod)
        recip_key = (target_hf, target_prod)
        stock_ledger[donor_key] = max(0.0, stock_ledger.get(donor_key, 0.0) - qty)
        stock_ledger[recip_key] = stock_ledger.get(recip_key, 0.0) + qty

        plan_transfers.append({
            "district": str(recip.get("district", "")),
            "product_id": target_prod,
            "medicine_name": str(recip.get("name1", f"Product #{target_prod}")),
            "recipient_hf_pk": target_hf,
            "recipient_facility_name": format_facility_label(recip),
            "recipient_risk_prob": round(float(recip[risk_col]), 4),
            "recipient_current_stock": int(recip.get("current_stock", 0.0)),
            **best,
        })

    total_units = int(sum(t["suggested_transfer_qty"] for t in plan_transfers))
    distances = [t["distance_km"] for t in plan_transfers if t["distance_km"] is not None]
    avg_dist = round(float(np.mean(distances)), 2) if distances else None

    result = {
        "scope": district or "National (All Districts)",
        "total_high_risk_pairs": int(len(deficits)),
        "matched_transfers": int(len(plan_transfers)),
        "unmatched_requiring_warehouse": int(max(0, len(deficits) - len(plan_transfers))),
        "total_units_rebalanced": total_units,
        "average_transfer_distance_km": avg_dist,
        "transfers": plan_transfers,
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

    return result
