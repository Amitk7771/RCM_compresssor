import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Mapping NASA C-MAPSS informative sensors to GAIL Centrifugal Gas Compressor Telemetry
COMPRESSOR_SENSOR_MAP = {
    "s2": "Suction_Gas_Temp_R",
    "s3": "LP_Stage_Discharge_Temp_R",
    "s4": "HP_Stage_Discharge_Temp_R",
    "s7": "Discharge_Header_Pressure_psia",
    "s8": "Turbine_Shaft_Speed_rpm",
    "s9": "Compressor_Rotor_Speed_rpm",
    "s11": "Stage_Pressure_Ratio_Static",
    "s12": "Fuel_Gas_Flow_Ratio",
    "s13": "Corrected_Rotor_Speed_rpm",
    "s14": "Lube_Oil_Header_Temp_R",
    "s15": "Seal_Gas_Diff_Pressure_Ratio",
    "s17": "Intercooler_Bleed_Enthalpy",
    "s20": "Dry_Gas_Seal_Vent_Flow",
    "s21": "Journal_Bearing_Drain_Temp",
}

INFORMATIVE_SENSORS = list(COMPRESSOR_SENSOR_MAP.keys())


def has_nasa_fd001_files(data_dir: str = DEFAULT_DATA_DIR) -> bool:
    """Checks whether all three NASA C-MAPSS FD001 files exist in `data_dir`."""
    required = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
    return all(os.path.isfile(os.path.join(data_dir, fname)) for fname in required)


def _read_cmapss_table(filepath: str, expected_cols: list) -> pd.DataFrame:
    """Safely reads whitespace-delimited NASA C-MAPSS files with trailing spaces."""
    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(expected_cols):
        raise ValueError(
            f"Expected {len(expected_cols)} columns in {os.path.basename(filepath)}, "
            f"found {df.shape[1]}."
        )
    df.columns = expected_cols
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_compressor_telemetry(data_dir: str = DEFAULT_DATA_DIR, max_rul_cap: int = 125):
    """
    Loads NASA C-MAPSS FD001 if present in `data_dir`, otherwise generates
    a physics-calibrated 100-unit run-to-failure compressor fleet dataset.
    """
    cols = ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
        f"s{i}" for i in range(1, 22)
    ]

    if has_nasa_fd001_files(data_dir):
        train_df = _read_cmapss_table(os.path.join(data_dir, "train_FD001.txt"), cols)
        test_df = _read_cmapss_table(os.path.join(data_dir, "test_FD001.txt"), cols)
        rul_raw = pd.read_csv(
            os.path.join(data_dir, "RUL_FD001.txt"), sep=r"\s+", header=None
        ).dropna(how="all")
        rul_values = rul_raw.iloc[:, 0].astype(float).values

        # Piece-wise linear RUL for complete run-to-failure training trajectories
        max_cycles = train_df.groupby("unit_id", as_index=False)["cycle"].max()
        max_cycles.columns = ["unit_id", "max_cycle"]
        train_df = train_df.merge(max_cycles, on="unit_id", how="left")
        train_df["RUL"] = (train_df["max_cycle"] - train_df["cycle"]).clip(upper=max_rul_cap)
        train_df.drop(columns=["max_cycle"], inplace=True)

        # Piece-wise linear RUL for truncated active test trajectories
        test_max = (
            test_df.groupby("unit_id", as_index=False)["cycle"]
            .max()
            .sort_values("unit_id")
            .reset_index(drop=True)
        )
        test_max.columns = ["unit_id", "max_cycle"]
        if len(rul_values) != len(test_max):
            raise ValueError(
                f"Mismatch between test units ({len(test_max)}) and "
                f"RUL_FD001 rows ({len(rul_values)})."
            )
        test_max["rul_end"] = rul_values
        test_df = test_df.merge(test_max, on="unit_id", how="left")
        test_df["RUL"] = (
            test_df["rul_end"] + (test_df["max_cycle"] - test_df["cycle"])
        ).clip(upper=max_rul_cap)
        test_df.drop(columns=["max_cycle", "rul_end"], inplace=True)
        source_label = "NASA C-MAPSS FD001 (Real Dataset)"
    else:
        train_df, test_df = _generate_synthetic_cmapss(max_rul_cap=max_rul_cap)
        source_label = "Physics-Calibrated C-MAPSS Fleet (Drop FD001 .txt files into /data to switch)"

    keep_cols = ["unit_id", "cycle"] + INFORMATIVE_SENSORS + ["RUL"]
    train_df = train_df[keep_cols].rename(columns=COMPRESSOR_SENSOR_MAP)
    test_df = test_df[keep_cols].rename(columns=COMPRESSOR_SENSOR_MAP)

    train_df["unit_id"] = train_df["unit_id"].astype(int)
    train_df["cycle"] = train_df["cycle"].astype(int)
    test_df["unit_id"] = test_df["unit_id"].astype(int)
    test_df["cycle"] = test_df["cycle"].astype(int)

    return train_df, test_df, source_label


def _generate_synthetic_cmapss(n_train: int = 80, n_test: int = 20, max_rul_cap: int = 125):
    """
    Generates Saxena et al. (2008) C-MAPSS physics-aligned exponential damage
    trajectories where failure occurs when cumulative wear reaches D_crit = 1.0.
    """
    rng = np.random.default_rng(42)
    records = []

    for uid in range(1, n_train + n_test + 1):
        split = "train" if uid <= n_train else "test"
        total_life = int(np.clip(rng.normal(210, 32), 145, 300))
        obs_life = total_life if split == "train" else int(total_life * rng.uniform(0.55, 0.92))

        d0 = rng.uniform(0.02, 0.10)
        k_shape = rng.uniform(2.8, 3.6)
        exp_k_minus_1 = np.exp(k_shape) - 1.0

        for c in range(1, obs_life + 1):
            frac = c / total_life
            damage = d0 + (1.0 - d0) * ((np.exp(k_shape * frac) - 1.0) / exp_k_minus_1)

            records.append({
                "unit_id": uid if split == "train" else uid - n_train,
                "cycle": c,
                "split": split,
                "s2": 642.0 + 2.6 * damage + rng.normal(0, 0.18),
                "s3": 1585.0 + 22.0 * damage + rng.normal(0, 1.4),
                "s4": 1400.0 + 30.0 * damage + rng.normal(0, 1.6),
                "s7": 554.0 - 4.5 * damage + rng.normal(0, 0.25),
                "s8": 2388.0 + 0.25 * damage + rng.normal(0, 0.02),
                "s9": 9050.0 + 28.0 * damage + rng.normal(0, 1.8),
                "s11": 47.4 + 1.65 * damage + rng.normal(0, 0.07),
                "s12": 521.8 - 3.6 * damage + rng.normal(0, 0.20),
                "s13": 2388.0 + 0.24 * damage + rng.normal(0, 0.02),
                "s14": 8135.0 + 24.0 * damage + rng.normal(0, 1.5),
                "s15": 8.42 + 0.36 * damage + rng.normal(0, 0.015),
                "s17": 392.0 + 5.5 * damage + rng.normal(0, 0.30),
                "s20": 38.9 - 0.90 * damage + rng.normal(0, 0.05),
                "s21": 23.35 - 0.55 * damage + rng.normal(0, 0.03),
                "RUL": float(min(max_rul_cap, total_life - c)),
            })

    df = pd.DataFrame(records)
    train_df = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    test_df = df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    return train_df, test_df


def load_spare_parts_bom() -> pd.DataFrame:
    """
    Returns realistic GAIL Natural Gas Compressor Station Spare Parts BOM
    with unit cost (INR), annual consumption, vendor lead time (operating cycles),
    and FMEA Risk Priority Number (RPN) for VED classification.
    """
    parts = [
        ("SP-101", "Tandem Dry Gas Seal Cartridge", "Shaft Sealing", 1850000, 2, 45, 360, 1),
        ("SP-102", "HP Centrifugal Impeller Rotor", "Gas Compression", 3200000, 1, 60, 320, 1),
        ("SP-103", "Tilting-Pad Thrust Bearing Assembly", "Rotor Support", 420000, 4, 30, 280, 2),
        ("SP-104", "Journal Bearing Shell Set", "Rotor Support", 260000, 5, 25, 240, 2),
        ("SP-105", "Lube Oil Main Screw Pump", "Lubrication", 310000, 2, 35, 290, 1),
        ("SP-106", "Anti-Surge Recycle Control Valve", "Surge Protection", 680000, 2, 40, 340, 1),
        ("SP-107", "Seal Gas Differential Pressure Transmitter", "Instrumentation", 48000, 6, 18, 260, 2),
        ("SP-108", "Lube Oil Pressure Safety Switch", "Lubrication", 12500, 10, 12, 310, 3),
        ("SP-109", "Dry Gas Seal Vent Solenoid Valve", "Shaft Sealing", 18000, 8, 14, 295, 2),
        ("SP-110", "RTD Bearing Temperature Sensor", "Instrumentation", 9500, 14, 10, 220, 4),
        ("SP-111", "Duplex Lube Oil Filter Element", "Lubrication", 14000, 24, 7, 150, 8),
        ("SP-112", "Suction Strainer Mesh Cartridge", "Gas Filtration", 35000, 12, 15, 140, 4),
        ("SP-113", "Coupling Flexible Disc Pack", "Drive Train", 195000, 3, 28, 180, 2),
        ("SP-114", "Intercooler Tube Bundle Gasket Kit", "Gas Cooling", 22000, 8, 14, 120, 4),
        ("SP-115", "Enclosure Ventilation Louver Actuator", "Auxiliary", 28000, 4, 20, 65, 2),
        ("SP-116", "Skid Drain Ball Valve 1-inch", "Auxiliary", 6500, 15, 7, 50, 6),
        ("SP-117", "Local Pressure Gauge (0-100 bar)", "Instrumentation", 4200, 18, 7, 45, 8),
        ("SP-118", "Viton O-Ring & Fastener Assortment", "General", 3000, 30, 5, 60, 15),
    ]
    columns = [
        "Part_ID",
        "Part_Name",
        "Subsystem",
        "Unit_Cost_INR",
        "Annual_Demand",
        "Lead_Time_Cycles",
        "RPN_Score",
        "Current_Stock",
    ]
    return pd.DataFrame(parts, columns=columns)
