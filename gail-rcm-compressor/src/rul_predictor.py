import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


def engineer_rolling_features(df: pd.DataFrame, sensor_cols: list, window: int = 5) -> pd.DataFrame:
    """Adds rolling mean and rolling standard deviation per compressor unit without fragmentation."""
    df_feat = df.copy().sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    new_cols = {}
    for col in sensor_cols:
        grp = df_feat.groupby("unit_id")[col]
        new_cols[f"{col}_roll_mean"] = grp.transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        new_cols[f"{col}_roll_std"] = (
            grp.transform(lambda x: x.rolling(window=window, min_periods=1).std())
            .fillna(0.0)
        )

    df_feat = pd.concat([df_feat, pd.DataFrame(new_cols, index=df_feat.index)], axis=1)
    return df_feat


def train_rul_random_forest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensor_cols: list,
    window: int = 5,
    n_estimators: int = 120,
    max_depth: int = 14,
):
    """
    Trains a Random Forest Regressor using unit-grouped validation
    to prevent trajectory leakage across compressor units.
    """
    train_feat = engineer_rolling_features(train_df, sensor_cols, window=window)
    test_feat = engineer_rolling_features(test_df, sensor_cols, window=window)

    feature_cols = (
        ["cycle"]
        + sensor_cols
        + [f"{c}_roll_mean" for c in sensor_cols]
        + [f"{c}_roll_std" for c in sensor_cols]
    )

    X = train_feat[feature_cols]
    y = train_feat["RUL"]
    groups = train_feat["unit_id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(X, y, groups=groups))

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    val_preds = model.predict(X.iloc[val_idx])
    val_rmse = float(np.sqrt(mean_squared_error(y.iloc[val_idx], val_preds)))
    val_r2 = float(r2_score(y.iloc[val_idx], val_preds))

    test_feat["Predicted_RUL"] = model.predict(test_feat[feature_cols])

    latest_fleet = (
        test_feat.sort_values("cycle")
        .groupby("unit_id", as_index=False)
        .last()[["unit_id", "cycle", "RUL", "Predicted_RUL"] + sensor_cols]
    )
    latest_fleet = latest_fleet.rename(columns={"RUL": "Actual_RUL"})

    raw_imp = pd.Series(model.feature_importances_, index=feature_cols)
    sensor_imp = {
        s: float(
            raw_imp.get(s, 0.0)
            + raw_imp.get(f"{s}_roll_mean", 0.0)
            + raw_imp.get(f"{s}_roll_std", 0.0)
        )
        for s in sensor_cols
    }
    imp_df = (
        pd.DataFrame({"Sensor": list(sensor_imp.keys()), "Importance": list(sensor_imp.values())})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model": model,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "test_trajectories": test_feat,
        "latest_fleet": latest_fleet,
        "feature_importance": imp_df,
    }
