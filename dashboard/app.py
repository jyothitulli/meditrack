"""
MediTrack: Hospital-Level Medicine Inventory, Prescriptive Rebalancing & Alerting Dashboard
100% Milestone Production Interface (Zero external Plotly JS CDN dependencies).
"""
import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    FEATURES_DATA_PATH,
    FEATURES_PARQUET_PATH,
    FEATURES_GZ_PATH,
    METRICS_PATH,
    BENCHMARK_RESULTS_PATH,
    CALIBRATION_CURVE_PATH,
    CALIBRATION_RESULTS_PATH,
    THRESHOLD_RESULTS_PATH,
    THRESHOLD_PLOT_PATH,
    ROC_COMPARISON_PATH,
    PR_COMPARISON_PATH,
    CONFUSION_MATRIX_PATH,
    SIMULATION_SUMMARY_PATH,
    EXPLAINABILITY_DIR,
    PREDICTION_HORIZON_LABEL,
    DATASET_DISTRICTS_COUNT,
    DATASET_FACILITIES_COUNT,
    DATASET_PRODUCTS_COUNT,
)
from src.ml.predict import MediTrackPredictor
from src.ml.explain import MediTrackExplainer
from src.ml.prescriptive import (
    calculate_reorder_quantity,
    find_district_rebalancing_transfers,
    generate_district_rebalancing_plan,
    format_facility_label,
    safe_days_of_stock,
)
from src.ml.simulation import simulate_inventory_risk, run_stress_test_scenarios
from src.alerts.notifier import generate_alerts, dispatch_alerts, load_alert_history

# Page configuration
st.set_page_config(
    page_title="MediTrack - Medicine Stock-Out Early Warning & Decision Support",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for healthcare dashboard styling
st.markdown("""
<style>
    .facility-subheading {
        color: #94a3b8;
        font-size: 1.02rem;
        margin-top: -10px;
        margin-bottom: 18px;
    }
    .status-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: #0f172a;
        border: 1px solid #334155;
        color: #38bdf8;
    }
</style>
""", unsafe_allow_html=True)


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_historical_data():
    if FEATURES_PARQUET_PATH.exists():
        df = pd.read_parquet(FEATURES_PARQUET_PATH)
    elif FEATURES_GZ_PATH.exists():
        df = pd.read_csv(FEATURES_GZ_PATH, compression="gzip")
    elif FEATURES_DATA_PATH.exists():
        df = pd.read_csv(FEATURES_DATA_PATH)
    else:
        return None
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_json_artifacts():
    return {
        "metrics": _read_json(METRICS_PATH),
        "benchmark": _read_json(BENCHMARK_RESULTS_PATH),
        "calibration": _read_json(CALIBRATION_RESULTS_PATH),
        "thresholds": _read_json(THRESHOLD_RESULTS_PATH),
        "simulation": _read_json(SIMULATION_SUMMARY_PATH),
    }


@st.cache_resource
def load_models(model_type: str = "calibrated"):
    predictor = MediTrackPredictor(model_type=model_type)
    explainer = MediTrackExplainer()
    return predictor, explainer


@st.cache_data
def compute_all_latest_predictions(_predictor, df: pd.DataFrame, model_type: str) -> pd.DataFrame:
    latest_snapshot = df.sort_values("date").groupby(["hf_pk", "productID"]).last().reset_index()
    preds = _predictor.predict_dataframe(latest_snapshot)
    preds["display_days_of_stock"] = [
        safe_days_of_stock(s, c)
        for s, c in zip(preds["current_stock"], preds["consumption_roll3_mean"])
    ]
    preds["facility_label"] = [format_facility_label(row) for _, row in preds.iterrows()]
    return preds


def main():
    df = load_historical_data()
    artifacts = load_json_artifacts()
    metrics = artifacts["metrics"]
    benchmark_data = artifacts["benchmark"]
    cal_data = artifacts["calibration"]
    thr_data = artifacts["thresholds"]
    sim_summary = artifacts["simulation"]

    if df is None:
        st.error("Processed features dataset not found. Please execute `python run_pipeline.py` first.")
        return

    # -------------------------------------------------------------
    # SIDEBAR NAVIGATION & MODEL SELECTOR
    # -------------------------------------------------------------
    st.sidebar.markdown("## 🏥 MediTrack v1.0")
    st.sidebar.caption("Explainable ML · Prescriptive · API-Ready")

    nav_selection = st.sidebar.radio(
        "Select View",
        [
            "🏥 Hospital Inventory",
            "🔄 Prescriptive Rebalancing",
            "🧪 Stress-Test Simulator",
            "🚨 Alert Center",
            "🏆 Model Tournament & Thresholds",
            "🎯 Probability Calibration",
            "📚 Methodology & API Docs",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    selected_model_type = st.sidebar.selectbox(
        "🧠 Active ML Model:",
        options=["calibrated", "gbm", "baseline"],
        format_func=lambda m: {
            "calibrated": "Calibrated Random Forest (Isotonic)",
            "gbm": "HistGradientBoosting (Fastest)",
            "baseline": "Baseline Random Forest (Balanced)",
        }[m],
        index=0,
    )

    try:
        predictor, explainer = load_models(selected_model_type)
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}. Run `python run_pipeline.py` first.")
        return

    all_preds_df = compute_all_latest_predictions(predictor, df, selected_model_type)
    risk_dot_map = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🔵"}

    st.sidebar.markdown("---")

    # -------------------------------------------------------------
    # VIEW 1: HOSPITAL INVENTORY
    # -------------------------------------------------------------
    if nav_selection == "🏥 Hospital Inventory":
        st.sidebar.markdown("### 🏥 Select Facility")

        unique_facilities = (
            all_preds_df[["hf_pk", "facility_type", "district"]]
            .drop_duplicates()
            .sort_values("hf_pk")
        )
        facility_map = {
            row["hf_pk"]: f"Facility ID: {row['hf_pk']} ({row['facility_type']} · {row['district']})"
            for _, row in unique_facilities.iterrows()
        }

        selected_hf_pk = st.sidebar.selectbox(
            "Select Health Facility:",
            options=list(facility_map.keys()),
            format_func=lambda x: facility_map[x],
            index=0,
        )

        fac_df = all_preds_df[all_preds_df["hf_pk"] == selected_hf_pk].copy()
        fac_info = unique_facilities[unique_facilities["hf_pk"] == selected_hf_pk].iloc[0]

        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔍 Inventory Filters")
        all_med_names = ["All Medicines"] + sorted(fac_df["name1"].unique().tolist())
        selected_med_filter = st.sidebar.selectbox("💊 Medicine:", all_med_names)
        risk_filter = st.sidebar.selectbox(
            "⚠️ Risk Level:", ["All Risks", "🔴 High Risk", "🟡 Medium Risk", "🔵 Low Risk"]
        )
        search_query = st.sidebar.text_input("🔍 Search Medicine Name:", "")

        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📌 Risk Legend")
        st.sidebar.markdown("- 🔴 **HIGH (≥50%)** — Immediate action")
        st.sidebar.markdown("- 🟡 **MEDIUM (20–50%)** — Monitor & plan")
        st.sidebar.markdown("- 🔵 **LOW (<20%)** — Adequate stock")
        st.sidebar.caption("Thresholds aligned to ~13.9% S2 empirical stockout base rate.")

        filtered_fac_df = fac_df.copy()
        if selected_med_filter != "All Medicines":
            filtered_fac_df = filtered_fac_df[filtered_fac_df["name1"] == selected_med_filter]
        if risk_filter == "🔴 High Risk":
            filtered_fac_df = filtered_fac_df[filtered_fac_df["risk_level"] == "HIGH"]
        elif risk_filter == "🟡 Medium Risk":
            filtered_fac_df = filtered_fac_df[filtered_fac_df["risk_level"] == "MEDIUM"]
        elif risk_filter == "🔵 Low Risk":
            filtered_fac_df = filtered_fac_df[filtered_fac_df["risk_level"] == "LOW"]
        if search_query.strip():
            filtered_fac_df = filtered_fac_df[
                filtered_fac_df["name1"].str.contains(search_query.strip(), case=False, na=False)
            ]

        st.markdown("# 🏥 Hospital Medicine Stock Overview")
        st.markdown(
            f"<div class='facility-subheading'>Facility: <b>ID {fac_info['hf_pk']}</b> &nbsp;|&nbsp; "
            f"Type: <b>{fac_info['facility_type']}</b> &nbsp;|&nbsp; "
            f"District: <b>{fac_info['district']}</b> &nbsp;|&nbsp; "
            f"Horizon: <b>{PREDICTION_HORIZON_LABEL}</b></div>",
            unsafe_allow_html=True,
        )

        total_meds = len(fac_df)
        high_risk_count = int((fac_df["risk_level"] == "HIGH").sum())
        med_risk_count = int((fac_df["risk_level"] == "MEDIUM").sum())
        low_risk_count = int((fac_df["risk_level"] == "LOW").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💊 Medicines Monitored", f"{total_meds}")
        c2.metric(
            "🔴 High Risk",
            f"{high_risk_count}",
            delta=f"{high_risk_count} critical" if high_risk_count > 0 else "0 critical",
            delta_color="inverse",
        )
        c3.metric("🟡 Medium Risk", f"{med_risk_count}")
        c4.metric("🔵 Low Risk", f"{low_risk_count}")

        st.markdown("---")
        st.subheader("💊 Medicine Stock-Out Risk Monitor")

        risk_rank_map = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        filtered_fac_df["risk_rank"] = filtered_fac_df["risk_level"].map(risk_rank_map)
        filtered_fac_df = filtered_fac_df.sort_values(
            ["risk_rank", "stockout_probability"], ascending=[True, False]
        ).reset_index(drop=True)

        if len(filtered_fac_df) > 0:
            table_df = pd.DataFrame({
                "Risk": filtered_fac_df["risk_level"].map(risk_dot_map),
                "Medicine": filtered_fac_df["name1"],
                "Stock Available": filtered_fac_df["current_stock"].map("{:,.0f} units".format),
                "3m Avg. Monthly Demand": filtered_fac_df["consumption_roll3_mean"].map("{:,.1f} units/mo".format),
                "Est. Days of Stock": filtered_fac_df["display_days_of_stock"].map(
                    lambda d: "365+ days" if d >= 365.0 else f"{d:.1f} days"
                ),
                "Stock-Out Risk": filtered_fac_df.apply(
                    lambda r: f"{risk_dot_map[r['risk_level']]} {r['risk_level']} · {r['stockout_probability']*100:.1f}%",
                    axis=1,
                ),
                "Prescriptive Order Qty": filtered_fac_df.apply(
                    lambda r: (
                        f"{calculate_reorder_quantity(r['current_stock'], r['consumption_roll3_mean'], r['consumption_roll3_std'])['recommended_order_qty']:,} units"
                        if r["risk_level"] in ["HIGH", "MEDIUM"]
                        else "0 (Adequate)"
                    ),
                    axis=1,
                ),
            })
            st.dataframe(
                table_df,
                use_container_width=True,
                hide_index=True,
                height=min(420, 40 + len(table_df) * 36),
            )
            st.download_button(
                "⬇️ Download Facility Risk Table (CSV)",
                data=table_df.to_csv(index=False).encode("utf-8"),
                file_name=f"meditrack_facility_{selected_hf_pk}_risks.csv",
                mime="text/csv",
            )
        else:
            st.info("No medicines match the selected filter criteria for this facility.")

        st.markdown("---")
        st.subheader("🔍 Medicine Risk Diagnosis & Longitudinal Trajectory")

        available_med_list = (
            filtered_fac_df["productID"].tolist() if len(filtered_fac_df) > 0 else fac_df["productID"].tolist()
        )
        selected_prod_id = st.selectbox(
            "Select a medicine to inspect risk diagnosis & historical trend:",
            options=available_med_list,
            format_func=lambda pid: (
                f"[{pid}] {fac_df[fac_df['productID'] == pid]['name1'].iloc[0]} "
                f"({risk_dot_map[fac_df[fac_df['productID'] == pid]['risk_level'].iloc[0]]} "
                f"{fac_df[fac_df['productID'] == pid]['risk_level'].iloc[0]})"
            ),
        )

        med_row = fac_df[fac_df["productID"] == selected_prod_id].iloc[0]
        pred_res = predictor.predict_single_instance(med_row.to_dict())
        explain_res = explainer.explain_instance(med_row)
        display_days = safe_days_of_stock(med_row["current_stock"], med_row["consumption_roll3_mean"])

        risk_tag_color = (
            "red" if pred_res["risk_level"] == "HIGH"
            else ("orange" if pred_res["risk_level"] == "MEDIUM" else "blue")
        )
        st.markdown(f"### {risk_dot_map[pred_res['risk_level']]} **{pred_res['medicine_name']}**")

        dk1, dk2, dk3, dk4, dk5 = st.columns(5)
        dk1.metric("Stock Available", f"{pred_res['current_stock']:,.0f} units")
        dk2.metric("Avg. Monthly Demand", f"{med_row['consumption_roll3_mean']:,.1f} units/mo")
        dk3.metric("Est. Days of Stock", "365+ days" if display_days >= 365.0 else f"{display_days:.1f} days")
        dk4.metric("Recommended Reorder", f"{pred_res['recommended_order_qty']:,} units")
        dk5.markdown(
            f"**Stock-Out Risk ({PREDICTION_HORIZON_LABEL})**\n\n"
            f"### :{risk_tag_color}[{risk_dot_map[pred_res['risk_level']]} {pred_res['risk_level']} · {pred_res['stockout_probability']*100:.1f}%]"
        )

        if pred_res["risk_level"] in ["HIGH", "MEDIUM"]:
            st.info(
                f"💡 **Prescriptive Action Plan**: Order **{pred_res['recommended_order_qty']:,} units** "
                f"to reach the Order-Up-To Level (includes **{pred_res['safety_stock']:,} units** safety stock "
                f"for 95% service level over a 14-day lead time). Check **🔄 Prescriptive Rebalancing** "
                f"for nearby donor clinics in **{fac_info['district']}**."
            )

        left_col, right_col = st.columns([3, 2])
        with left_col:
            st.markdown("##### 📈 Historical Longitudinal Trajectory (2019–2023)")
            history = df[(df["hf_pk"] == selected_hf_pk) & (df["productID"] == selected_prod_id)].sort_values("date")
            chart_data = history.set_index("date")[["closeBalance", "consumption"]].rename(
                columns={
                    "closeBalance": "Closing Physical Stock",
                    "consumption": "Monthly Dispensed Demand",
                }
            )
            # Native Streamlit chart (no dynamic JS CDN imports)
            st.line_chart(chart_data, color=["#3b82f6", "#f97316"], height=320)

        with right_col:
            st.markdown("##### 🤖 Why is this medicine at risk?")
            st.caption("Local SHAP decision-factor breakdown (TreeExplainer on RF features):")
            for narrative in explain_res["narratives"]:
                if "increased" in narrative:
                    st.warning(f"⚠️ {narrative}")
                else:
                    st.info(f"✅ {narrative}")

            st.markdown("###### Top Contributing Features")
            contrib_df = pd.DataFrame(explain_res["top_contributions"][:5])
            contrib_df["shap_value"] = contrib_df["shap_value"].map("{:+.4f}".format)
            contrib_df["value"] = contrib_df["value"].map("{:.2f}".format)
            st.dataframe(
                contrib_df[["feature", "value", "impact", "shap_value"]].rename(
                    columns={"feature": "Feature", "value": "Value", "impact": "Direction", "shap_value": "SHAP Impact"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    # -------------------------------------------------------------
    # VIEW 2: PRESCRIPTIVE GEOSPATIAL REBALANCING
    # -------------------------------------------------------------
    elif nav_selection == "🔄 Prescriptive Rebalancing":
        st.markdown("# 🔄 Geospatial Intra-District Lateral Stock Rebalancing")
        st.caption("Distance-aware (Haversine km) transfer optimizer pairing deficit clinics with safe surplus donors.")

        districts = sorted(all_preds_df["district"].dropna().unique().tolist())
        selected_district = st.selectbox("Select Healthcare District:", districts, index=0)

        dist_df = all_preds_df[all_preds_df["district"] == selected_district].copy()
        high_risk_dist = dist_df[dist_df["risk_level"] == "HIGH"].copy()

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("District Clinics", f"{dist_df['hf_pk'].nunique():,}")
        r2.metric("Critical Alerts (HIGH)", f"{len(high_risk_dist):,}")
        r3.metric("Medicines Monitored", f"{dist_df['productID'].nunique()}")
        surplus_count = int((dist_df["display_days_of_stock"] >= 60.0).sum())
        r4.metric("Surplus Pools (≥60d)", f"{surplus_count:,}")

        min_surplus = st.slider("Minimum Donor Surplus Runway (days):", 30, 120, 45, step=5)
        reserve_buffer = st.slider("Mandatory Donor Safety Buffer (days):", 15, 60, 30, step=5)

        tab_single, tab_batch = st.tabs(["🚑 Single Clinic Donor Finder & Map", "📋 District-Wide Batch Transfer Plan"])

        with tab_single:
            if high_risk_dist.empty:
                st.success(f"No clinics in {selected_district} currently exhibit HIGH stock-out risk.")
            else:
                deficit_options = high_risk_dist.sort_values("stockout_probability", ascending=False).reset_index(drop=True)
                deficit_options["option_label"] = deficit_options.apply(
                    lambda r: (
                        f"{r['facility_label']} — {r['name1']} "
                        f"(Stock: {r['current_stock']:,.0f}, Days: {r['display_days_of_stock']:.1f}d, "
                        f"Risk: {r['stockout_probability']*100:.1f}%)"
                    ),
                    axis=1,
                )
                sel_idx = st.selectbox(
                    "Select a critical deficit to locate nearest safe donor clinics:",
                    options=deficit_options.index.tolist(),
                    format_func=lambda idx: deficit_options.loc[idx, "option_label"],
                )
                selected_row = deficit_options.loc[sel_idx]
                target_hf = int(selected_row["hf_pk"])
                target_prod = int(selected_row["productID"])

                transfers = find_district_rebalancing_transfers(
                    snapshot_df=dist_df,
                    target_hf_pk=target_hf,
                    target_product_id=target_prod,
                    min_surplus_days=float(min_surplus),
                    reserve_days_buffer=float(reserve_buffer),
                )

                st.markdown(f"#### Candidate Donors for **{selected_row['name1']}** in **{selected_district}**")
                if not transfers:
                    st.warning(
                        f"No safe donor facility in {selected_district} meets the ≥{min_surplus}-day surplus rule "
                        f"with low risk. Issue a central warehouse replenishment order instead."
                    )
                else:
                    t_df = pd.DataFrame(transfers)
                    display_df = pd.DataFrame({
                        "Donor Facility": t_df["donor_facility_name"],
                        "Distance (km)": t_df["distance_km"].map(lambda d: f"{d:.1f} km" if pd.notna(d) else "N/A"),
                        "Donor Stock": t_df["donor_current_stock"].map("{:,} units".format),
                        "Donor Runway": t_df["donor_days_of_stock"].map(lambda d: "365+ d" if d >= 365 else f"{d:.1f} d"),
                        "Suggested Transfer": t_df["suggested_transfer_qty"].map("{:,} units".format),
                        "Donor Post-Transfer": t_df["donor_post_transfer_days"].map(lambda d: "365+ d" if d >= 365 else f"{d:.1f} d"),
                        "Recipient Post-Transfer": t_df["recipient_post_transfer_days"].map(lambda d: "365+ d" if d >= 365 else f"{d:.1f} d"),
                    })
                    st.dataframe(display_df, use_container_width=True, hide_index=True)

                    # Native Streamlit Map showing recipient (red) and top donors (green)
                    map_points = []
                    if pd.notna(selected_row.get("lat")) and pd.notna(selected_row.get("long")):
                        map_points.append({
                            "lat": float(selected_row["lat"]),
                            "lon": float(selected_row["long"]),
                            "color": "#ef4444",
                            "size": 120,
                        })
                    for tr in transfers[:15]:
                        if tr["donor_lat"] is not None and tr["donor_long"] is not None:
                            map_points.append({
                                "lat": float(tr["donor_lat"]),
                                "lon": float(tr["donor_long"]),
                                "color": "#10b981",
                                "size": 80,
                            })
                    if map_points:
                        st.markdown("##### 🗺️ Transfer Network Map (🔴 Recipient Clinic · 🟢 Surplus Donor Clinics)")
                        st.map(pd.DataFrame(map_points), color="color", size="size", zoom=9)

        with tab_batch:
            plan = generate_district_rebalancing_plan(
                snapshot_df=dist_df,
                district=selected_district,
                min_surplus_days=float(min_surplus),
                reserve_days_buffer=float(reserve_buffer),
                max_transfers=100,
            )
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Matched Transfers", f"{plan['matched_transfers']}")
            p2.metric("Units Rebalanced", f"{plan['total_units_rebalanced']:,}")
            p3.metric("Need Central Warehouse", f"{plan['unmatched_requiring_warehouse']}")
            p4.metric(
                "Avg. Transfer Distance",
                f"{plan['average_transfer_distance_km']:.1f} km" if plan["average_transfer_distance_km"] is not None else "N/A",
            )
            if plan["transfers"]:
                plan_df = pd.DataFrame(plan["transfers"])
                show_cols = [
                    "medicine_name", "recipient_facility_name", "donor_facility_name",
                    "distance_km", "suggested_transfer_qty", "recipient_risk_prob",
                    "donor_post_transfer_days", "recipient_post_transfer_days",
                ]
                st.dataframe(plan_df[show_cols], use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Export District Rebalancing Plan (CSV)",
                    data=plan_df[show_cols].to_csv(index=False).encode("utf-8"),
                    file_name=f"meditrack_rebalancing_{selected_district.replace(' ', '_').lower()}.csv",
                    mime="text/csv",
                )
            else:
                st.info("No feasible intra-district lateral transfers under current surplus/buffer rules.")

    # -------------------------------------------------------------
    # VIEW 3: MONTE CARLO STRESS-TEST SIMULATOR
    # -------------------------------------------------------------
    elif nav_selection == "🧪 Stress-Test Simulator":
        st.markdown("# 🧪 Monte Carlo Lead-Time & Demand Surge Simulator")
        st.caption("Stress-test clinic stock resilience across stochastic daily demand and delayed replenishment shocks.")

        scol1, scol2, scol3 = st.columns(3)
        with scol1:
            sim_stock = st.number_input("Current Physical Stock (units)", min_value=0.0, value=120.0, step=10.0)
            sim_monthly = st.number_input("Average Monthly Demand (units/mo)", min_value=1.0, value=180.0, step=10.0)
            sim_std = st.number_input("Monthly Demand Std Dev (units)", min_value=0.0, value=35.0, step=5.0)
        with scol2:
            sim_lt_mean = st.slider("Expected Supplier Lead Time (days)", 1, 60, 14)
            sim_lt_std = st.slider("Lead-Time Uncertainty Std Dev (days)", 0, 20, 4)
            sim_incoming = st.number_input("Incoming Order Quantity (units)", min_value=0.0, value=200.0, step=20.0)
        with scol3:
            sim_surge = st.slider("Demand Surge Multiplier (e.g. Malaria Peak)", 0.5, 2.5, 1.0, step=0.05)
            sim_horizon = st.slider("Simulation Horizon (days)", 14, 90, 30)
            sim_iters = st.select_slider("Monte Carlo Iterations", options=[250, 500, 1000, 2000], value=1000)

        sim_res = simulate_inventory_risk(
            current_stock=sim_stock,
            monthly_consumption=sim_monthly,
            consumption_std=sim_std,
            horizon_days=sim_horizon,
            lead_time_mean_days=float(sim_lt_mean),
            lead_time_std_days=float(sim_lt_std),
            incoming_order_qty=sim_incoming,
            demand_surge_multiplier=sim_surge,
            n_simulations=sim_iters,
        )

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Stockout Probability", f"{sim_res['stockout_probability']*100:.1f}%")
        m2.metric("Expected Unmet Demand", f"{sim_res['expected_unmet_demand']:.1f} units")
        m3.metric("Median Days to Stockout", f"{sim_res['median_days_to_stockout']:.1f} days")
        m4.metric("Resilient Order Qty (P95)", f"{sim_res['recommended_resilient_order_qty']:,} units")

        traj = sim_res["daily_trajectory"]
        traj_df = pd.DataFrame({
            "Day": traj["days"],
            "P10 (Worst-Case Stock)": traj["p10_stock"],
            "P50 (Median Stock)": traj["p50_stock"],
            "P90 (Optimistic Stock)": traj["p90_stock"],
        }).set_index("Day")
        st.subheader("📉 Projected Inventory Fan Chart (P10 / P50 / P90 Percentiles)")
        st.line_chart(traj_df, color=["#ef4444", "#3b82f6", "#10b981"], height=320)

        st.subheader("⚡ Standardized Disruption Stress-Test Comparison")
        scenarios = run_stress_test_scenarios(
            current_stock=sim_stock,
            monthly_consumption=sim_monthly,
            consumption_std=sim_std,
            incoming_order_qty=sim_incoming,
            n_simulations=min(sim_iters, 500),
        )
        scen_rows = [
            {
                "Scenario": name,
                "Stockout Prob.": f"{v['stockout_probability']*100:.1f}%",
                "Expected Unmet Demand": f"{v['expected_unmet_demand']:.1f} units",
                "Median Days to Stockout": f"{v['median_days_to_stockout']:.1f} days",
                "Resilient Order Qty": f"{v['recommended_resilient_order_qty']:,} units",
            }
            for name, v in scenarios.items()
        ]
        st.dataframe(pd.DataFrame(scen_rows), use_container_width=True, hide_index=True)

        if sim_summary:
            st.info(
                f"📊 **High-Risk Cohort Benchmark** (top {sim_summary['sampled_pairs']} highest-risk facility-medicine pairs): "
                f"Mean stockout prob rises from **{sim_summary['mean_baseline_stockout_prob']*100:.1f}%** (baseline) "
                f"to **{sim_summary['mean_surge_stockout_prob']*100:.1f}%** (+35% demand surge) "
                f"and **{sim_summary['mean_compound_stockout_prob']*100:.1f}%** (compound 28d delay + surge)."
            )

    # -------------------------------------------------------------
    # VIEW 4: ALERT CENTER & NOTIFICATION DISPATCH
    # -------------------------------------------------------------
    elif nav_selection == "🚨 Alert Center":
        st.markdown("# 🚨 Early-Warning Alert Center & Notification Dispatcher")
        st.caption("Severity-tiered alerts with deduplication, SMS/Email/Webhook payload previews, and audit trail logging.")

        acol1, acol2, acol3 = st.columns(3)
        districts = ["All Districts"] + sorted(all_preds_df["district"].dropna().unique().tolist())
        sel_alert_district = acol1.selectbox("Filter by District:", districts)
        min_sev = acol2.selectbox("Minimum Severity:", ["CRITICAL", "WARNING", "WATCH"], index=1)
        max_n = acol3.slider("Max Alerts to Display:", 10, 100, 30, step=10)

        alerts = generate_alerts(
            predictions_df=all_preds_df,
            min_severity=min_sev,
            district=None if sel_alert_district == "All Districts" else sel_alert_district,
            max_alerts=max_n,
        )

        crit_cnt = sum(1 for a in alerts if a["severity"] == "CRITICAL")
        warn_cnt = sum(1 for a in alerts if a["severity"] == "WARNING")
        watch_cnt = sum(1 for a in alerts if a["severity"] == "WATCH")
        k1, k2, k3 = st.columns(3)
        k1.metric("🚨 CRITICAL", f"{crit_cnt}")
        k2.metric("⚠️ WARNING", f"{warn_cnt}")
        k3.metric("👀 WATCH", f"{watch_cnt}")

        if alerts:
            alert_df = pd.DataFrame([
                {
                    "Alert ID": a["alert_id"],
                    "Severity": a["severity"],
                    "District": a["district"],
                    "Facility": a["facility_name"],
                    "Medicine": a["medicine_name"],
                    "Risk %": f"{a['stockout_probability']*100:.1f}%",
                    "Days Left": f"{a['days_of_stock']:.1f} d",
                    "Order Qty": f"{a['recommended_order_qty']:,}",
                }
                for a in alerts
            ])
            st.dataframe(alert_df, use_container_width=True, hide_index=True)

            dcol1, dcol2 = st.columns([1, 1])
            with dcol1:
                channel = st.selectbox("Dispatch Channel (Safe Mode):", ["dry_run", "sms", "email", "webhook"])
                if st.button("📨 Dispatch Alerts to Audit Log", type="primary"):
                    summary = dispatch_alerts(alerts, channel=channel)
                    st.success(
                        f"Logged **{summary['dispatched_count']}** new alert(s) "
                        f"({summary['skipped_duplicates']} duplicate(s) skipped) via `{summary['channel']}`."
                    )
            with dcol2:
                st.download_button(
                    "⬇️ Download Alert Queue (CSV)",
                    data=alert_df.to_csv(index=False).encode("utf-8"),
                    file_name="meditrack_active_alerts.csv",
                    mime="text/csv",
                )

            with st.expander("🔍 Preview Sample SMS / Email / Webhook Payloads"):
                sample_alert = alerts[0]
                st.markdown("**SMS (≤160 chars):**")
                st.code(sample_alert["sms_preview"], language="text")
                st.markdown("**Email Payload:**")
                st.json(sample_alert["email_preview"])
                st.markdown("**Webhook JSON Payload:**")
                st.json(sample_alert["webhook_payload"])
        else:
            st.success("No alerts match the selected district and severity threshold.")

        st.markdown("---")
        st.subheader("📜 Dispatch Audit History")
        history = load_alert_history()
        if history:
            st.dataframe(pd.DataFrame(history[-25:][::-1]), use_container_width=True, hide_index=True)
        else:
            st.caption("No alerts have been dispatched yet. Click **Dispatch Alerts to Audit Log** above.")

    # -------------------------------------------------------------
    # VIEW 5: MODEL TOURNAMENT & THRESHOLD OPTIMIZATION
    # -------------------------------------------------------------
    elif nav_selection == "🏆 Model Tournament & Thresholds":
        st.markdown("# 🏆 Multi-Model Tournament, Walk-Forward CV & Threshold Optimization")
        st.caption("Evaluated on 92,406 unseen chronological 2023 test instances with zero temporal leakage.")

        if benchmark_data and "tournament_holdout_test" in benchmark_data:
            holdout_res = benchmark_data["tournament_holdout_test"]
            tourney_rows = [
                {
                    "Algorithm": name,
                    "Recall": f"{m['recall_stockout_class']*100:.2f}%",
                    "Precision": f"{m['precision']*100:.2f}%",
                    "F1-Score": f"{m['f1_score']:.4f}",
                    "ROC-AUC": f"{m['roc_auc']:.4f}",
                    "PR-AUC": f"{m['pr_auc']:.4f}",
                    "Brier": f"{m['brier_score']:.4f}",
                    "Train Time": f"{m['training_time_seconds']:.2f}s",
                    "Latency": f"{m['inference_latency_ms_per_sample']:.4f} ms",
                }
                for name, m in holdout_res.items()
            ]
            st.dataframe(pd.DataFrame(tourney_rows), use_container_width=True, hide_index=True)

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if ROC_COMPARISON_PATH.exists():
                    st.image(str(ROC_COMPARISON_PATH), caption="ROC Curves (2023 Holdout)")
            with bcol2:
                if PR_COMPARISON_PATH.exists():
                    st.image(str(PR_COMPARISON_PATH), caption="Precision-Recall Curves (2023 Holdout)")

            if "walk_forward_temporal_cv" in benchmark_data:
                st.markdown("---")
                st.subheader("⏳ Walk-Forward Temporal Cross-Validation (3 Expanding Windows)")
                cv_rows = [
                    {
                        "Algorithm": name,
                        "Mean Recall ± Std": f"{s['mean_recall']*100:.2f}% ± {s['std_recall']*100:.2f}%",
                        "Mean F1 ± Std": f"{s['mean_f1']:.4f} ± {s['std_f1']:.4f}",
                        "Mean ROC-AUC ± Std": f"{s['mean_roc_auc']:.4f} ± {s['std_roc_auc']:.4f}",
                    }
                    for name, s in benchmark_data["walk_forward_temporal_cv"].items()
                ]
                st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

        if thr_data:
            st.markdown("---")
            st.subheader("🎚️ Decision Threshold Optimization")
            tcol1, tcol2 = st.columns([1, 1])
            with tcol1:
                if THRESHOLD_PLOT_PATH.exists():
                    st.image(str(THRESHOLD_PLOT_PATH), caption="Precision / Recall / F1 / Alert Rate Trade-Off")
            with tcol2:
                ops = thr_data["operating_points"]
                ops_rows = [
                    {
                        "Strategy": label,
                        "Threshold": f"{vals['threshold']:.2f}",
                        "Recall": f"{vals['recall']*100:.1f}%",
                        "Precision": f"{vals['precision']*100:.1f}%",
                        "F1": f"{vals['f1_score']:.4f}",
                        "Alert Rate": f"{vals['alert_rate']*100:.1f}%",
                    }
                    for label, vals in [
                        ("F1-Optimal", ops["f1_optimal"]),
                        ("High-Recall Screening (≥80%)", ops["high_recall_screening"]),
                        ("Cost-Sensitive (FN=5×FP)", ops["cost_sensitive_5to1"]),
                    ]
                ]
                st.dataframe(pd.DataFrame(ops_rows), use_container_width=True, hide_index=True)
                st.caption(f"Optimized on `{thr_data['model_file']}` across {thr_data['test_samples']:,} holdout records.")

        if metrics:
            st.markdown("---")
            st.subheader("🔍 Baseline Confusion Matrix & Feature Importance")
            vcol1, vcol2 = st.columns(2)
            with vcol1:
                if CONFUSION_MATRIX_PATH.exists():
                    st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix (2023 Holdout)")
            with vcol2:
                feat_imp_df = (
                    pd.DataFrame([{"Feature": k, "Importance": v} for k, v in metrics["feature_importances"].items()])
                    .sort_values("Importance", ascending=False)
                    .set_index("Feature")
                )
                st.bar_chart(feat_imp_df, color="#3b82f6", height=320)

    # -------------------------------------------------------------
    # VIEW 6: PROBABILITY CALIBRATION
    # -------------------------------------------------------------
    elif nav_selection == "🎯 Probability Calibration":
        st.markdown("# 🎯 Model Probability Calibration & Reliability")
        st.caption("Aligning predicted risk scores with true empirical stockout frequencies.")

        if cal_data:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Optimal Calibrator", cal_data["best_method"])
            c2.metric(
                "Brier Score (Best)",
                f"{cal_data['best_brier']:.4f}",
                delta=f"-{cal_data['brier_improvement_pct']:.1f}% vs uncalibrated",
            )
            c3.metric(
                "ECE (Best)",
                f"{cal_data['best_ece']:.4f}",
                delta=f"-{cal_data['ece_improvement_pct']:.1f}% vs uncalibrated",
            )
            c4.metric("Validation Set (2022)", f"{cal_data['val_samples']:,}")

        cal_col1, cal_col2 = st.columns([1, 1])
        with cal_col1:
            if CALIBRATION_CURVE_PATH.exists():
                st.image(str(CALIBRATION_CURVE_PATH), caption="Reliability Diagram (2023 Holdout)")
            else:
                st.info("Run `python -m src.ml.calibrate` to generate the reliability diagram.")
        with cal_col2:
            if cal_data:
                cal_rows = [
                    {
                        "Method": name,
                        "Brier Score": f"{cal_data[key]['brier_score']:.5f}",
                        "ECE": f"{cal_data[key]['ece']:.5f}",
                    }
                    for name, key in [
                        ("Uncalibrated RF", "uncalibrated"),
                        ("Platt Scaling (Sigmoid)", "sigmoid"),
                        ("Isotonic Regression", "isotonic"),
                    ]
                ]
                st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)
            st.markdown("""
            **Why Calibration Matters**:
            - Raw balanced tree ensembles push probabilities toward 0.50, inflating false alarms and distorting budget prioritization.
            - Fitting Isotonic Regression / Platt Scaling on the **chronological 2022 validation window** produces trustworthy posterior probabilities without leaking 2023 test data.
            """)

    # -------------------------------------------------------------
    # VIEW 7: METHODOLOGY & API DOCUMENTATION
    # -------------------------------------------------------------
    elif nav_selection == "📚 Methodology & API Docs":
        st.markdown("# 📚 About MediTrack & API Documentation (100% Complete)")

        st.markdown(f"""
        ### Dataset Provenance
        - **Source**: S2 Longitudinal Medicine Consumption and Inventory Dataset (Data Dryad [DOI: 10.5061/dryad.h9w0vt4tw](https://doi.org/10.5061/dryad.h9w0vt4tw)).
        - **Reference**: Chung et al., *"Improving access to essential medicines via decision-aware machine learning"*, *Nature*, 2026.
        - **Scale**: **457,225** records across **{DATASET_FACILITIES_COUNT:,}** public health facilities, **{DATASET_DISTRICTS_COUNT}** districts, and **{DATASET_PRODUCTS_COUNT}** essential medicines (Oct 2019 – Nov 2023).

        ---

        ### Project Evolution: 30% → 50% → 100%
        | Dimension | 30% Prototype | 50% Milestone | 100% Production Version |
        |---|---|---|---|
        | **Models** | Single Random Forest | 3-Model Tournament + Walk-Forward CV | + Calibrated Isotonic + Threshold Optimization |
        | **Features** | 14 baseline features | 19 features (v2 seasonality & surge) | 19 zero-leakage features + capped runway guardrails |
        | **Prescriptive** | None | Basic ROQ + unmapped transfers | Haversine distance-aware rebalancing + batch district plan + GPS map |
        | **Risk Simulation** | None | None | Monte Carlo lead-time & demand surge stress-test simulator |
        | **Alerting** | None | None | Deduplicated SMS/Email/Webhook alert center + JSON audit log |
        | **Integration** | Dashboard only | Dashboard only | Full FastAPI REST API microservice (`/docs`, 12 endpoints) |
        | **Dashboard** | 2 views (Plotly JS) | 5 views (Plotly JS) | 7 views (100% native charts — zero dynamic JS CDN errors) |
        | **Deployment** | Local script | Streamlit Cloud | Dockerfile + docker-compose + GitHub Actions CI + Streamlit Cloud |

        ---

        ### Production REST API Endpoints (`uvicorn api.main:app --port 8000`)
        | Method | Endpoint | Purpose |
        |---|---|---|
        | `GET` | `/health` | Service liveness & model artifact status |
        | `GET` | `/model-info` | Feature schema, horizon, and risk thresholds |
        | `GET` | `/metrics` | Tournament, calibration, threshold & simulation JSON metrics |
        | `GET` | `/districts` | Risk summary across all 16 districts |
        | `GET` | `/facilities` | Filterable facility list with GPS coordinates |
        | `POST` | `/predict` | Single facility-medicine prediction + ROQ |
        | `POST` | `/predict/batch` | Batch inference (up to 500 records) |
        | `POST` | `/reorder` | Order-Up-To & Safety Stock calculator |
        | `POST` | `/rebalance` | Single-clinic donor finder or batch district rebalancing plan |
        | `POST` | `/simulate` | Monte Carlo inventory stress test + 4 disruption scenarios |
        | `POST` | `/alerts/generate` | Generate & optionally dispatch prioritized alerts |
        | `GET` | `/alerts/history` | Alert dispatch audit trail |

        ---

        ### Clinical & Decision-Support Disclaimer
        MediTrack provides probabilistic early warnings, simulated stress tests, and suggested replenishment/transfer plans to support authorized healthcare supply chain managers. It is not a substitute for official clinical or national medical store protocols.
        """)


if __name__ == "__main__":
    main()
