"""
MediTrack Monte Carlo Supply-Chain Risk & Lead-Time Stress-Test Simulator (100% Milestone)
Simulates stochastic daily demand and uncertain supplier lead times over N iterations
to quantify stockout probability under disruption, expected unmet demand, and resilient safety stock.
"""
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.utils.config import (
    RANDOM_SEED,
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_REVIEW_PERIOD_DAYS,
    SIMULATION_SUMMARY_PATH,
)


def simulate_inventory_risk(
    current_stock: float,
    monthly_consumption: float,
    consumption_std: float = 0.0,
    horizon_days: int = DEFAULT_REVIEW_PERIOD_DAYS,
    lead_time_mean_days: float = DEFAULT_LEAD_TIME_DAYS,
    lead_time_std_days: float = 4.0,
    incoming_order_qty: float = 0.0,
    demand_surge_multiplier: float = 1.0,
    n_simulations: int = 1000,
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Runs vectorized Monte Carlo simulation of inventory depletion under uncertain demand & lead time.

    Returns:
        Dictionary containing stockout probability, expected unmet demand, percentile ending stock,
        recommended resilient order quantity, and a representative daily trajectory summary.
    """
    rng = np.random.default_rng(seed)
    n_sims = max(100, int(n_simulations))
    horizon = max(1, int(horizon_days))
    stock0 = max(0.0, float(current_stock))
    surge = max(0.1, float(demand_surge_multiplier))

    daily_mean = max(0.0, float(monthly_consumption)) / 30.0 * surge
    daily_std = max(0.0, float(consumption_std)) / np.sqrt(30.0) * surge
    if daily_std <= 0.0 and daily_mean > 0.0:
        # Realistic coefficient of variation fallback (25%) for empirical clinics
        daily_std = 0.25 * daily_mean

    # Simulate daily demand matrix: (n_sims, horizon)
    if daily_mean > 0:
        daily_demand = np.clip(
            rng.normal(loc=daily_mean, scale=daily_std, size=(n_sims, horizon)),
            a_min=0.0,
            a_max=None,
        )
    else:
        daily_demand = np.zeros((n_sims, horizon))

    # Simulate replenishment arrival day (clipped to >= 1)
    if incoming_order_qty > 0:
        arrivals = np.clip(
            np.round(rng.normal(loc=lead_time_mean_days, scale=max(0.0, lead_time_std_days), size=n_sims)).astype(int),
            a_min=1,
            a_max=horizon + 60,
        )
    else:
        arrivals = np.full(n_sims, horizon + 999, dtype=int)

    # Track daily stock trajectories
    stock_paths = np.zeros((n_sims, horizon), dtype=float)
    running_stock = np.full(n_sims, stock0, dtype=float)
    stockout_flags = np.zeros(n_sims, dtype=bool)
    unmet_demand = np.zeros(n_sims, dtype=float)
    days_until_stockout = np.full(n_sims, float(horizon), dtype=float)

    for day in range(horizon):
        day_num = day + 1
        if incoming_order_qty > 0:
            arrived_mask = arrivals == day_num
            if np.any(arrived_mask):
                running_stock[arrived_mask] += float(incoming_order_qty)

        running_stock = running_stock - daily_demand[:, day]
        shortage_mask = running_stock < 0.0
        if np.any(shortage_mask):
            newly_stocked_out = shortage_mask & (~stockout_flags)
            days_until_stockout[newly_stocked_out] = float(day_num)
            stockout_flags |= shortage_mask
            unmet_demand[shortage_mask] += -running_stock[shortage_mask]
            running_stock[shortage_mask] = 0.0

        stock_paths[:, day] = running_stock

    total_horizon_demand = daily_demand.sum(axis=1)
    ending_stock = stock_paths[:, -1]

    # Service-level recommendation: 95th percentile of demand during (lead_time + horizon)
    # minus current stock
    effective_window = max(horizon, int(np.ceil(lead_time_mean_days + 1.65 * lead_time_std_days)))
    resilient_target = float(np.percentile(total_horizon_demand, 95)) * (effective_window / horizon)
    recommended_resilient_qty = int(np.ceil(max(0.0, resilient_target - stock0)))

    return {
        "n_simulations": n_sims,
        "horizon_days": horizon,
        "current_stock": round(stock0, 1),
        "demand_surge_multiplier": round(surge, 2),
        "lead_time_mean_days": round(float(lead_time_mean_days), 1),
        "lead_time_std_days": round(float(lead_time_std_days), 1),
        "incoming_order_qty": round(float(incoming_order_qty), 1),
        "stockout_probability": round(float(stockout_flags.mean()), 4),
        "expected_unmet_demand": round(float(unmet_demand.mean()), 1),
        "median_days_to_stockout": round(float(np.median(days_until_stockout)), 1),
        "p5_ending_stock": round(float(np.percentile(ending_stock, 5)), 1),
        "p50_ending_stock": round(float(np.percentile(ending_stock, 50)), 1),
        "p95_ending_stock": round(float(np.percentile(ending_stock, 95)), 1),
        "recommended_resilient_order_qty": recommended_resilient_qty,
        "daily_trajectory": {
            "days": list(range(1, horizon + 1)),
            "p10_stock": [round(float(x), 1) for x in np.percentile(stock_paths, 10, axis=0)],
            "p50_stock": [round(float(x), 1) for x in np.percentile(stock_paths, 50, axis=0)],
            "p90_stock": [round(float(x), 1) for x in np.percentile(stock_paths, 90, axis=0)],
        },
    }


def run_stress_test_scenarios(
    current_stock: float,
    monthly_consumption: float,
    consumption_std: float = 0.0,
    incoming_order_qty: float = 0.0,
    n_simulations: int = 1000,
    seed: int = RANDOM_SEED
) -> Dict[str, Dict[str, Any]]:
    """
    Runs 4 standardized healthcare supply-chain stress scenarios:
    1. Baseline (14d lead time, normal demand)
    2. Delayed Supply (+7d lead time shock)
    3. Monsoon / Disease Surge (+35% demand surge)
    4. Compound Crisis (+14d delay & +35% demand surge)
    """
    scenarios = {
        "Baseline (14d LT, 1.0x Demand)": dict(lead_time_mean_days=14.0, lead_time_std_days=3.0, demand_surge_multiplier=1.0),
        "Delayed Supply (21d LT, 1.0x Demand)": dict(lead_time_mean_days=21.0, lead_time_std_days=5.0, demand_surge_multiplier=1.0),
        "Disease Surge (14d LT, 1.35x Demand)": dict(lead_time_mean_days=14.0, lead_time_std_days=3.0, demand_surge_multiplier=1.35),
        "Compound Crisis (28d LT, 1.35x Demand)": dict(lead_time_mean_days=28.0, lead_time_std_days=7.0, demand_surge_multiplier=1.35),
    }
    return {
        name: simulate_inventory_risk(
            current_stock=current_stock,
            monthly_consumption=monthly_consumption,
            consumption_std=consumption_std,
            incoming_order_qty=incoming_order_qty,
            n_simulations=n_simulations,
            seed=seed,
            **params,
        )
        for name, params in scenarios.items()
    }


def export_portfolio_simulation_summary(snapshot_df, sample_size: int = 200, save_path: Path = SIMULATION_SUMMARY_PATH) -> Dict[str, Any]:
    """
    Runs Monte Carlo stress tests across a deterministic sample of active high/medium-risk pairs
    and saves portfolio resilience statistics to JSON.
    """
    sample = snapshot_df.head(sample_size)
    baseline_probs, surge_probs, compound_probs = [], [], []
    for _, row in sample.iterrows():
        stock = float(row.get("current_stock", 0.0))
        cons = float(row.get("consumption_roll3_mean", row.get("current_consumption", 0.0)))
        std = float(row.get("consumption_roll3_std", 0.0))
        base = simulate_inventory_risk(stock, cons, std, n_simulations=300, seed=RANDOM_SEED)
        surge = simulate_inventory_risk(stock, cons, std, demand_surge_multiplier=1.35, n_simulations=300, seed=RANDOM_SEED)
        comp = simulate_inventory_risk(stock, cons, std, lead_time_mean_days=28.0, lead_time_std_days=7.0, demand_surge_multiplier=1.35, n_simulations=300, seed=RANDOM_SEED)
        baseline_probs.append(base["stockout_probability"])
        surge_probs.append(surge["stockout_probability"])
        compound_probs.append(comp["stockout_probability"])

    summary = {
        "sampled_pairs": int(len(sample)),
        "mean_baseline_stockout_prob": round(float(np.mean(baseline_probs)), 4) if baseline_probs else 0.0,
        "mean_surge_stockout_prob": round(float(np.mean(surge_probs)), 4) if surge_probs else 0.0,
        "mean_compound_stockout_prob": round(float(np.mean(compound_probs)), 4) if compound_probs else 0.0,
        "pct_pairs_high_risk_baseline": round(float(np.mean([p >= 0.5 for p in baseline_probs])) * 100.0, 2) if baseline_probs else 0.0,
        "pct_pairs_high_risk_compound": round(float(np.mean([p >= 0.5 for p in compound_probs])) * 100.0, 2) if compound_probs else 0.0,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    return summary
