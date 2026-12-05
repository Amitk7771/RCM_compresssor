import numpy as np
import pandas as pd


def classify_abc_ved_and_optimize(
    bom_df: pd.DataFrame,
    min_fleet_rul: float,
    safety_buffer_cycles: int = 10,
    service_level_z: float = 1.65,
) -> pd.DataFrame:
    """
    Performs ABC (Annual Consumption Value) and VED (FMEA RPN Criticality)
    classification, maps to 3x3 RCM Inventory Policy, and triggers dynamic
    RUL-based procurement alerts.
    """
    df = bom_df.copy()
    df["Annual_Usage_Value"] = df["Unit_Cost_INR"] * df["Annual_Demand"]
    df = df.sort_values("Annual_Usage_Value", ascending=False).reset_index(drop=True)

    total_value = float(df["Annual_Usage_Value"].sum())
    df["Cum_Value_Pct"] = (df["Annual_Usage_Value"].cumsum() / total_value) * 100.0
    prev_cum_pct = df["Cum_Value_Pct"].shift(1, fill_value=0.0)

    # Standard Pareto ABC split (70% / 20% / 10%) including threshold-crossing item
    def assign_abc(prev_pct):
        if prev_pct < 70.0:
            return "A"
        if prev_pct < 90.0:
            return "B"
        return "C"

    df["ABC_Class"] = prev_cum_pct.apply(assign_abc)

    # VED Classification anchored to FMEA Risk Priority Number (RPN)
    def assign_ved(rpn):
        if rpn >= 250:
            return "V"
        if rpn >= 120:
            return "E"
        return "D"

    df["VED_Class"] = df["RPN_Score"].apply(assign_ved)
    df["ABC_VED_Matrix"] = df["ABC_Class"] + "-" + df["VED_Class"]

    cat_1 = {"A-V", "A-E", "A-D", "B-V", "C-V"}
    cat_2 = {"B-E", "B-D", "C-E"}

    def assign_policy(cell):
        if cell in cat_1:
            return "Category I: Strict Control / Zero Stockout Tolerance"
        if cell in cat_2:
            return "Category II: Moderate Control / Periodic Review"
        return "Category III: Loose Control / Bulk EOQ Ordering"

    df["Control_Category"] = df["ABC_VED_Matrix"].apply(assign_policy)

    # Dynamic Reorder Point (ROP) assuming 1 operating year = 365 cycles
    daily_demand = df["Annual_Demand"] / 365.0
    demand_std = np.sqrt(daily_demand)
    df["Base_ROP"] = np.ceil(
        (daily_demand * df["Lead_Time_Cycles"])
        + service_level_z * demand_std * np.sqrt(df["Lead_Time_Cycles"])
    ).astype(int)

    # RUL-Coupled Procurement Trigger
    def procurement_action(row):
        trigger_window = int(row["Lead_Time_Cycles"]) + int(safety_buffer_cycles)
        if min_fleet_rul <= trigger_window and row["VED_Class"] in {"V", "E"}:
            return f"EXPEDITE ORDER NOW (Min RUL {min_fleet_rul:.0f} <= Lead+Buffer {trigger_window} cyc)"
        if row["Current_Stock"] <= row["Base_ROP"]:
            return "STANDARD REORDER (Stock <= ROP)"
        return "OPTIMAL STOCK"

    df["RCM_Procurement_Status"] = df.apply(procurement_action, axis=1)
    return df


def build_abc_ved_grid(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Returns a complete 3x3 ABC x VED part count matrix with zero-filled cells."""
    grid = (
        inventory_df.groupby(["ABC_Class", "VED_Class"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["A", "B", "C"], columns=["V", "E", "D"], fill_value=0)
    )
    return grid
