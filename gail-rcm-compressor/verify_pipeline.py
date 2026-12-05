"""Standalone verification script to validate environment and end-to-end RCM pipeline."""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import (
    COMPRESSOR_SENSOR_MAP,
    DEFAULT_DATA_DIR,
    INFORMATIVE_SENSORS,
    load_compressor_telemetry,
    load_spare_parts_bom,
)
from src.weibull_engine import fit_fleet_weibull
from src.rul_predictor import train_rul_random_forest
from src.rcm_inventory import build_abc_ved_grid, classify_abc_ved_and_optimize


def main():
    train_df, test_df, source_lbl = load_compressor_telemetry(DEFAULT_DATA_DIR)
    sensor_names = [COMPRESSOR_SENSOR_MAP[s] for s in INFORMATIVE_SENSORS]

    weibull_res = fit_fleet_weibull(train_df, test_df)
    rf_res = train_rul_random_forest(train_df, test_df, sensor_cols=sensor_names)
    bom_df = load_spare_parts_bom()
    min_rul = float(rf_res["latest_fleet"]["Predicted_RUL"].min())
    inv_df = classify_abc_ved_and_optimize(bom_df, min_fleet_rul=min_rul)
    grid = build_abc_ved_grid(inv_df)

    print(f"[OK] Telemetry Source : {source_lbl}")
    print(f"[OK] Weibull MLE      : beta={weibull_res['beta']:.3f}, eta={weibull_res['eta']:.1f}, B10={weibull_res['b10_life']:.1f}")
    print(f"[OK] Random Forest    : RMSE={rf_res['val_rmse']:.2f} cycles, R2={rf_res['val_r2']:.3f}")
    print(f"[OK] Min Fleet RUL    : {min_rul:.1f} cycles")
    print(f"[OK] ABC-VED Grid Sum : {int(grid.values.sum())} spare parts classified")
    print("All pipeline checks passed. Launch UI with: streamlit run app.py")


if __name__ == "__main__":
    main()
