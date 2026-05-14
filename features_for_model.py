from aggregator import aggregate_weekly
from clean_data import df
import pandas as pd
import numpy as np

def build_features(weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Engineers features from weekly aggregated data for predicting total_spend.

    Features created:
    - Lag features: spend from previous 1, 2, 3, 4 weeks
    - Rolling stats: 4-week rolling mean and std of total_spend
    - Rolling category spend means (4-week)
    - Calendar features: month, week_of_year, quarter
    - Derived: txn_count, spend_per_txn from lag-1

    Returns:
        X : pd.DataFrame — feature matrix (rows with NaN lags dropped)
        y : pd.Series    — target (total_spend)
    """
    df_feat = weekly.copy()

    # ── Lag features ─────────────────────────────────────────────────────────
    for lag in [1, 2, 3, 4]:
        df_feat[f"spend_lag_{lag}"] = df_feat["total_spend"].shift(lag)

    # ── Rolling statistics (4-week window, using only past data) ─────────────
    df_feat["rolling_mean_4w"] = (
        df_feat["total_spend"].shift(1).rolling(window=4).mean()
    )
    df_feat["rolling_std_4w"] = (
        df_feat["total_spend"].shift(1).rolling(window=4).std()
    )
    df_feat["rolling_max_4w"] = (
        df_feat["total_spend"].shift(1).rolling(window=4).max()
    )
    df_feat["rolling_min_4w"] = (
        df_feat["total_spend"].shift(1).rolling(window=4).min()
    )

    # ── Spend per transaction (lag-1) ─────────────────────────────────────────
    df_feat["txn_count_lag1"] = df_feat["txn_count"].shift(1)
    df_feat["spend_per_txn_lag1"] = (
        df_feat["spend_lag_1"] / df_feat["txn_count_lag1"].replace(0, np.nan)
    )

    # ── Rolling category spend means (4-week, using shift to avoid leakage) ──
    spend_cols = [c for c in df_feat.columns if c.startswith("spend_Category_")]
    for col in spend_cols:
        short = col.replace("spend_Category_", "cat_roll4_")
        df_feat[short] = df_feat[col].shift(1).rolling(window=4).mean()

    # ── Calendar features already present; keep them ─────────────────────────
    # month, week_of_year, quarter

    # ── Cyclical encoding for month and week_of_year ─────────────────────────
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12)
    df_feat["week_sin"]  = np.sin(2 * np.pi * df_feat["week_of_year"] / 52)
    df_feat["week_cos"]  = np.cos(2 * np.pi * df_feat["week_of_year"] / 52)

    # ── Define feature columns ────────────────────────────────────────────────
    lag_cols     = [f"spend_lag_{i}" for i in [1, 2, 3, 4]]
    roll_cols    = ["rolling_mean_4w", "rolling_std_4w", "rolling_max_4w", "rolling_min_4w"]
    txn_cols     = ["txn_count_lag1", "spend_per_txn_lag1"]
    cat_cols     = [c for c in df_feat.columns if c.startswith("cat_roll4_")]
    cal_cols     = ["month", "week_of_year", "quarter",
                    "month_sin", "month_cos", "week_sin", "week_cos"]

    feature_cols = lag_cols + roll_cols + txn_cols + cat_cols + cal_cols

    # ── Drop rows where any lag/rolling feature is NaN ────────────────────────
    df_clean = df_feat.dropna(subset=feature_cols).reset_index(drop=True)

    X = df_clean[feature_cols]
    y = df_clean["total_spend"]

    print(f"Feature matrix shape : {X.shape}")
    print(f"Target shape         : {y.shape}")
    print(f"Features used        : {len(feature_cols)}")
    print(f"\nFeature list:\n" + "\n".join(f"  {f}" for f in feature_cols))

    return X, y


if __name__ == "__main__":
    weekly = aggregate_weekly(df)
    X, y = build_features(weekly)
    print("\nSample feature row (last week):")
    print(X.iloc[-1])