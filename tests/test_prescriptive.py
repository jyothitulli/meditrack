"""
Unit tests for Prescriptive Analytics (100% Milestone):
- Recommended Reorder Quantity (ROQ)
- Haversine geospatial distance calculation
- Intra-District Lateral Stock Transfer Rebalancing (with stockout_probability risk filtering)
- Batch district rebalancing plan (no donor double-counting)
"""
import pandas as pd
import numpy as np
from src.ml.prescriptive import (
    calculate_reorder_quantity,
    find_district_rebalancing_transfers,
    generate_district_rebalancing_plan,
    haversine_distance_km,
    safe_days_of_stock,
)


def test_calculate_reorder_quantity_deficit():
    res = calculate_reorder_quantity(
        current_stock=15.0,
        monthly_consumption=300.0,
        consumption_std=20.0,
        lead_time_days=14,
        review_period_days=30,
    )
    assert res["daily_consumption"] == 10.0
    assert res["estimated_days_of_stock"] == 1.5
    assert res["safety_stock"] >= 70
    assert res["recommended_order_qty"] > 400


def test_calculate_reorder_quantity_surplus():
    res = calculate_reorder_quantity(
        current_stock=5000.0,
        monthly_consumption=30.0,
        lead_time_days=14,
        review_period_days=30,
    )
    assert res["recommended_order_qty"] == 0
    assert res["estimated_days_of_stock"] == 365.0  # capped cleanly


def test_haversine_distance_and_safe_days():
    assert haversine_distance_km(8.484, -13.234, 8.484, -13.234) == 0.0
    d = haversine_distance_km(8.484, -13.234, 7.876, -11.187)  # Freetown -> Kenema
    assert 200.0 < d < 260.0
    assert haversine_distance_km(np.nan, -13.0, 8.0, -13.0) is None
    assert safe_days_of_stock(1000.0, 0.0) == 365.0
    assert safe_days_of_stock(0.0, 0.0) == 0.0


def test_find_district_rebalancing_transfers_filters_risk_and_sorts_by_distance():
    snapshot_df = pd.DataFrame([
        {
            "hf_pk": 1001,
            "facility_type": "MCHP",
            "district": "Kenema",
            "lat": 7.88,
            "long": -11.19,
            "productID": 101,
            "name1": "Oxytocin",
            "current_stock": 5.0,
            "consumption_roll3_mean": 60.0,
            "estimated_days_of_stock": 2.5,
            "stockout_probability": 0.85,
        },
        {
            "hf_pk": 1002,
            "facility_type": "CHC",
            "district": "Kenema",
            "lat": 7.90,
            "long": -11.20,  # ~2.5 km away (closer)
            "productID": 101,
            "name1": "Oxytocin",
            "current_stock": 800.0,
            "consumption_roll3_mean": 60.0,
            "estimated_days_of_stock": 400.0,
            "stockout_probability": 0.05,
        },
        {
            "hf_pk": 1004,
            "facility_type": "Hospital",
            "district": "Kenema",
            "lat": 8.05,
            "long": -11.35,  # further away
            "productID": 101,
            "name1": "Oxytocin",
            "current_stock": 900.0,
            "consumption_roll3_mean": 60.0,
            "estimated_days_of_stock": 450.0,
            "stockout_probability": 0.04,
        },
        {
            "hf_pk": 1005,
            "facility_type": "CHP",
            "district": "Kenema",
            "lat": 7.885,
            "long": -11.191,
            "productID": 101,
            "name1": "Oxytocin",
            "current_stock": 300.0,
            "consumption_roll3_mean": 60.0,
            "estimated_days_of_stock": 150.0,
            "stockout_probability": 0.65,  # High risk -> MUST be excluded!
        },
        {
            "hf_pk": 1003,
            "facility_type": "Hospital",
            "district": "Bo",  # Different district -> excluded
            "lat": 7.96,
            "long": -11.74,
            "productID": 101,
            "name1": "Oxytocin",
            "current_stock": 900.0,
            "consumption_roll3_mean": 60.0,
            "estimated_days_of_stock": 450.0,
            "stockout_probability": 0.02,
        },
    ])

    transfers = find_district_rebalancing_transfers(
        snapshot_df=snapshot_df,
        target_hf_pk=1001,
        target_product_id=101,
        min_surplus_days=60.0,
        reserve_days_buffer=30.0,
    )
    assert len(transfers) == 2
    # Closest donor (1002) ranked first
    assert transfers[0]["donor_hf_pk"] == 1002
    assert transfers[0]["distance_km"] < transfers[1]["distance_km"]
    # High-risk clinic 1005 excluded
    assert all(t["donor_hf_pk"] != 1005 for t in transfers)
    assert transfers[0]["donor_post_transfer_days"] >= 30.0


def test_generate_district_rebalancing_plan_no_double_counting():
    snapshot_df = pd.DataFrame([
        {
            "hf_pk": 1, "facility_type": "MCHP", "district": "Kenema", "lat": 7.88, "long": -11.19,
            "productID": 10, "name1": "ORS", "current_stock": 0.0,
            "consumption_roll3_mean": 60.0, "estimated_days_of_stock": 0.0, "stockout_probability": 0.90,
        },
        {
            "hf_pk": 2, "facility_type": "MCHP", "district": "Kenema", "lat": 7.89, "long": -11.19,
            "productID": 10, "name1": "ORS", "current_stock": 0.0,
            "consumption_roll3_mean": 60.0, "estimated_days_of_stock": 0.0, "stockout_probability": 0.85,
        },
        {
            "hf_pk": 3, "facility_type": "CHC", "district": "Kenema", "lat": 7.885, "long": -11.195,
            "productID": 10, "name1": "ORS", "current_stock": 140.0,  # Reserve=60, spare=80
            "consumption_roll3_mean": 60.0, "estimated_days_of_stock": 70.0, "stockout_probability": 0.05,
        },
    ])
    plan = generate_district_rebalancing_plan(snapshot_df, district="Kenema", min_surplus_days=45.0, reserve_days_buffer=30.0)
    # Recipient 1 takes 60 units (remaining spare = 20); Recipient 2 takes remaining 20 units
    assert plan["total_units_rebalanced"] <= 80
    assert plan["matched_transfers"] == 2
