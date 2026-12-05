import os
import sys

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import (
    COMPRESSOR_SENSOR_MAP,
    DEFAULT_DATA_DIR,
    INFORMATIVE_SENSORS,
    has_nasa_fd001_files,
    load_compressor_telemetry,
    load_spare_parts_bom,
)
from src.weibull_engine import fit_fleet_weibull
from src.rul_predictor import train_rul_random_forest
from src.rcm_inventory import build_abc_ved_grid, classify_abc_ved_and_optimize

st.set_page_config(
    page_title="GAIL Compressor RCM & Spare Parts Optimizer",
    layout="wide",
)

st.title("GAIL Compressor Station: Reliability-Centered Maintenance & Spare Parts Optimization")
st.caption(
    "Integrated Weibull Survival Modeling, Random Forest RUL Prognostics & ABC-VED Dynamic Inventory Control"
)

# Sidebar Controls
st.sidebar.header("RCM & Model Parameters")
rul_cap = st.sidebar.slider("Piece-wise Linear RUL Cap (Cycles)", 80, 150, 125, step=5)
roll_window = st.sidebar.slider("Sensor Rolling Window (Cycles)", 3, 15, 5)
n_trees = st.sidebar.slider("Random Forest Estimators", 50, 250, 120, step=10)
safety_buffer = st.sidebar.slider("Procurement Safety Buffer (Cycles)", 5, 30, 12)


@st.cache_data
def run_full_pipeline(rul_cap_val: int, window_val: int, trees_val: int, real_data_present: bool):
    train_df, test_df, source_lbl = load_compressor_telemetry(
        data_dir=DEFAULT_DATA_DIR, max_rul_cap=rul_cap_val
    )
    sensor_names = [COMPRESSOR_SENSOR_MAP[s] for s in INFORMATIVE_SENSORS]
    weibull_res = fit_fleet_weibull(train_df, test_df)
    rf_res = train_rul_random_forest(
        train_df,
        test_df,
        sensor_cols=sensor_names,
        window=window_val,
        n_estimators=trees_val,
    )
    bom_df = load_spare_parts_bom()
    return train_df, test_df, source_lbl, weibull_res, rf_res, bom_df


real_data_flag = has_nasa_fd001_files(DEFAULT_DATA_DIR)
train_df, test_df, source_lbl, weibull_res, rf_res, bom_df = run_full_pipeline(
    rul_cap, roll_window, n_trees, real_data_flag
)

st.info(
    f"**Active Telemetry Source:** {source_lbl} | "
    f"**Weibull Estimator:** {weibull_res['estimator_used']} "
    f"({weibull_res['n_failed']} failed, {weibull_res['n_censored']} right-censored units)"
)

latest_fleet = rf_res["latest_fleet"]
min_fleet_rul = float(latest_fleet["Predicted_RUL"].min())
critical_unit = int(latest_fleet.loc[latest_fleet["Predicted_RUL"].idxmin(), "unit_id"])

inventory_df = classify_abc_ved_and_optimize(
    bom_df, min_fleet_rul=min_fleet_rul, safety_buffer_cycles=safety_buffer
)

# Top KPI Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Weibull Shape (β)",
    f"{weibull_res['beta']:.2f}",
    weibull_res["regime"].split("(")[0].strip(),
)
k2.metric(
    "B10 Safe Operating Life",
    f"{weibull_res['b10_life']:.0f} cycles",
    f"η = {weibull_res['eta']:.0f}",
)
k3.metric(
    "RF Validation RMSE",
    f"{rf_res['val_rmse']:.2f} cycles",
    f"R² = {rf_res['val_r2']:.3f}",
)
k4.metric(
    "Lowest Active Fleet RUL",
    f"{min_fleet_rul:.1f} cycles",
    f"Compressor Unit #{critical_unit}",
    delta_color="inverse",
)

tab1, tab2, tab3 = st.tabs([
    "1. Weibull Reliability & RCM Policy",
    "2. Random Forest RUL Prognostics",
    "3. ABC-VED Spare Parts Optimization",
])

# TAB 1: WEIBULL ANALYSIS
with tab1:
    st.subheader("Fleet Survival & Hazard Rate Modeling (MLE with Right-Censoring)")
    st.success(f"**Recommended RCM Strategy:** {weibull_res['rcm_policy']}")

    c1, c2 = st.columns(2)
    curve = weibull_res["curve_df"]
    with c1:
        fig_rel = px.line(
            curve,
            x="Cycle",
            y=["Reliability_R_t", "Unreliability_F_t"],
            title="Reliability R(t) vs. Cumulative Failure Probability F(t)",
            labels={"value": "Probability", "variable": "Function"},
        )
        fig_rel.add_vline(
            x=weibull_res["b10_life"],
            line_dash="dash",
            annotation_text=f"B10 ({weibull_res['b10_life']:.0f})",
        )
        st.plotly_chart(fig_rel, use_container_width=True)

    with c2:
        fig_haz = px.line(
            curve,
            x="Cycle",
            y="Hazard_Rate_h_t",
            title=f"Instantaneous Hazard Rate h(t) — β = {weibull_res['beta']:.2f}",
            labels={"Hazard_Rate_h_t": "Failure Rate h(t)"},
        )
        st.plotly_chart(fig_haz, use_container_width=True)

# TAB 2: RANDOM FOREST RUL
with tab2:
    st.subheader("Condition-Based Remaining Useful Life (RUL) Prediction")
    col_a, col_b = st.columns([1.4, 1])

    with col_a:
        unit_options = sorted(int(u) for u in test_df["unit_id"].unique())
        default_idx = unit_options.index(critical_unit) if critical_unit in unit_options else 0
        selected_unit = st.selectbox(
            "Select Active Compressor Unit to Inspect Degradation Trajectory:",
            options=unit_options,
            index=default_idx,
        )
        unit_traj = rf_res["test_trajectories"][
            rf_res["test_trajectories"]["unit_id"] == selected_unit
        ]
        fig_rul = go.Figure()
        fig_rul.add_trace(
            go.Scatter(
                x=unit_traj["cycle"],
                y=unit_traj["RUL"],
                name="True RUL (Capped)",
                line=dict(dash="dash"),
            )
        )
        fig_rul.add_trace(
            go.Scatter(
                x=unit_traj["cycle"],
                y=unit_traj["Predicted_RUL"],
                name="Random Forest Predicted RUL",
            )
        )
        fig_rul.update_layout(
            title=f"Compressor Unit #{selected_unit} — RUL Degradation Curve",
            xaxis_title="Operating Cycle",
            yaxis_title="Remaining Useful Life (Cycles)",
        )
        st.plotly_chart(fig_rul, use_container_width=True)

    with col_b:
        fig_imp = px.bar(
            rf_res["feature_importance"].head(8),
            x="Importance",
            y="Sensor",
            orientation="h",
            title="Top Degrading Compressor Sensors (Feature Importance)",
        )
        fig_imp.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("### Active Fleet Health Summary (Sorted by Urgency)")
    fleet_display = (
        latest_fleet[["unit_id", "cycle", "Actual_RUL", "Predicted_RUL"]]
        .sort_values("Predicted_RUL")
        .copy()
    )
    fleet_display["Actual_RUL"] = fleet_display["Actual_RUL"].round(1)
    fleet_display["Predicted_RUL"] = fleet_display["Predicted_RUL"].round(1)
    st.dataframe(fleet_display, use_container_width=True, hide_index=True)

# TAB 3: ABC-VED SPARE PARTS
with tab3:
    st.subheader("RUL-Coupled ABC-VED Spare Parts Criticality & Procurement Engine")
    st.write(
        f"Procurement alerts dynamically cross-reference **Minimum Active Fleet RUL ({min_fleet_rul:.1f} cycles)** "
        f"against each spare part's **Vendor Lead Time + {safety_buffer}-cycle Safety Buffer**."
    )

    c_left, c_right = st.columns([1, 1.3])
    with c_left:
        abc_ved_grid = build_abc_ved_grid(inventory_df)
        fig_mat = px.imshow(
            abc_ved_grid,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="VED Criticality", y="ABC Value Class", color="Parts"),
            title="ABC-VED 3×3 Criticality Matrix (Part Count)",
            aspect="auto",
        )
        fig_mat.update_xaxes(side="top")
        st.plotly_chart(fig_mat, use_container_width=True)

    with c_right:
        fig_pareto = px.bar(
            inventory_df,
            x="Part_ID",
            y="Annual_Usage_Value",
            color="ABC_Class",
            category_orders={"ABC_Class": ["A", "B", "C"]},
            title="Annual Spare Consumption Value (INR) — Pareto ABC Split",
            hover_data=["Part_Name", "VED_Class", "RPN_Score"],
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

    st.markdown("### Spare Parts Action & Dynamic Reorder Table")
    display_cols = [
        "Part_ID",
        "Part_Name",
        "Subsystem",
        "ABC_VED_Matrix",
        "Control_Category",
        "Lead_Time_Cycles",
        "Current_Stock",
        "Base_ROP",
        "RCM_Procurement_Status",
    ]
    st.dataframe(inventory_df[display_cols], use_container_width=True, hide_index=True)

    csv_report = inventory_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download RCM Procurement Action Plan (CSV)",
        data=csv_report,
        file_name="gail_rcm_spare_parts_action_plan.csv",
        mime="text/csv",
    )
