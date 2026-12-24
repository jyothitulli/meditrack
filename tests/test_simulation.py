"""
Unit tests for Monte Carlo Supply-Chain Risk & Lead-Time Stress-Test Simulator (100% Milestone).
"""
from src.ml.simulation import simulate_inventory_risk, run_stress_test_scenarios


def test_simulate_zero_stock_high_risk():
    res = simulate_inventory_risk(
        current_stock=0.0,
        monthly_consumption=300.0,
        consumption_std=30.0,
        horizon_days=30,
        incoming_order_qty=0.0,
        n_simulations=300,
        seed=42,
    )
    assert res["stockout_probability"] == 1.0
    assert res["expected_unmet_demand"] > 0.0
    assert res["recommended_resilient_order_qty"] > 0
    assert len(res["daily_trajectory"]["days"]) == 30


def test_simulate_high_stock_low_risk():
    res = simulate_inventory_risk(
        current_stock=5000.0,
        monthly_consumption=30.0,
        consumption_std=5.0,
        horizon_days=30,
        n_simulations=300,
        seed=42,
    )
    assert res["stockout_probability"] == 0.0
    assert res["expected_unmet_demand"] == 0.0
    assert res["recommended_resilient_order_qty"] == 0


def test_stress_test_scenarios_monotonicity():
    scenarios = run_stress_test_scenarios(
        current_stock=120.0,
        monthly_consumption=240.0,
        consumption_std=40.0,
        incoming_order_qty=180.0,
        n_simulations=400,
        seed=42,
    )
    assert len(scenarios) == 4
    base_prob = scenarios["Baseline (14d LT, 1.0x Demand)"]["stockout_probability"]
    compound_prob = scenarios["Compound Crisis (28d LT, 1.35x Demand)"]["stockout_probability"]
    assert compound_prob >= base_prob
