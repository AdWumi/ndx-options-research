"""Phase 6 daily market, volatility, curve, and regime feature engineering.

All trailing features use strictly past/contemporary data (no lookahead).
Any ex-post evaluation columns are explicitly suffixed with `_expost_`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.calculations import compute_realized_vol_estimators, interpolate_zero_rate

CM_TENORS = (10, 30, 60, 91, 182, 365, 730)


def build_constant_maturity_rates(zero_curve_df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate zero_curve onto fixed constant-maturity tenors per trading day."""
    rows = []
    for dt, g in zero_curve_df.sort_values(["date", "days"]).groupby("date", sort=True):
        d_grid = g["days"].to_numpy(dtype=float)
        ldf_grid = g["log_df"].to_numpy(dtype=float)
        r_vals = interpolate_zero_rate(d_grid, ldf_grid, np.array(CM_TENORS, dtype=float))
        row = {
            "date": dt,
            "curve_regime": g["curve_regime"].iloc[0],
            "is_stale_repeat": bool(g["is_stale_repeat"].iloc[0]),
            "zc_min_days": int(d_grid.min()),
            "zc_max_days": int(d_grid.max()),
            "zc_n_tenors": int(len(d_grid)),
        }
        for tenor, rv in zip(CM_TENORS, r_vals):
            row[f"r_{tenor}d"] = float(rv)
        row["rate_slope_365_30"] = row["r_365d"] - row["r_30d"]
        row["rate_slope_730_91"] = row["r_730d"] - row["r_91d"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_vol_surface_daily_features(vol_surface_df: pd.DataFrame) -> pd.DataFrame:
    """Extract ATM IV term structure, skew, curvature, and missing-day flags from vol_surface_std."""
    vs = vol_surface_df.copy()
    valid = vs[~vs["is_null_iv"]]

    # Flag the 17 full-surface missing dates in 2020
    all_dates = pd.DataFrame({"date": sorted(vs["date"].unique())})
    null_frac = vs.groupby("date")["is_null_iv"].mean().rename("vs_null_frac").reset_index()

    # ATM IV = mean of +50 call and -50 put delta IV per tenor
    atm = (
        valid[valid["delta"].abs() == 50]
        .groupby(["date", "days"])["impl_volatility"]
        .mean()
        .unstack("days")
    )
    atm_cols = {}
    for tenor in (10, 30, 60, 91, 182, 365, 730):
        if tenor in atm.columns:
            atm_cols[f"atm_iv_{tenor}d"] = atm[tenor]
    atm_df = pd.DataFrame(atm_cols).reset_index()

    # 30-day & 91-day 25-delta skew and butterfly curvature
    def _wing_stats(tenor: int, suffix: str) -> pd.DataFrame:
        sub = valid[valid["days"] == tenor]
        p25 = sub[(sub["delta"] == -25) & (sub["cp_flag"] == "P")].set_index("date")["impl_volatility"]
        c25 = sub[(sub["delta"] == 25) & (sub["cp_flag"] == "C")].set_index("date")["impl_volatility"]
        p10 = sub[(sub["delta"] == -10) & (sub["cp_flag"] == "P")].set_index("date")["impl_volatility"]
        c10 = sub[(sub["delta"] == 10) & (sub["cp_flag"] == "C")].set_index("date")["impl_volatility"]
        a50 = sub[sub["delta"].abs() == 50].groupby("date")["impl_volatility"].mean()
        w = pd.DataFrame(
            {
                f"iv_p25_{suffix}": p25,
                f"iv_c25_{suffix}": c25,
                f"skew_25d_{suffix}": p25 - c25,
                f"skew_10d_{suffix}": p10 - c10,
                f"butterfly_25d_{suffix}": 0.5 * (p25 + c25) - a50,
            }
        )
        return w.reset_index()

    out = (
        all_dates.merge(null_frac, on="date", how="left")
        .merge(atm_df, on="date", how="left")
        .merge(_wing_stats(30, "30d"), on="date", how="left")
        .merge(_wing_stats(91, "91d"), on="date", how="left")
    )
    out["vol_surface_missing_day"] = out["vs_null_frac"] > 0.5
    out["iv_term_slope_91_30"] = out["atm_iv_91d"] - out["atm_iv_30d"]
    out["iv_term_slope_365_30"] = out["atm_iv_365d"] - out["atm_iv_30d"]
    out["iv_term_ratio_30_91"] = out["atm_iv_30d"] / out["atm_iv_91d"]
    return out


def build_daily_features(
    spot_df: pd.DataFrame,
    dividend_df: pd.DataFrame,
    zero_curve_df: pd.DataFrame,
    vol_surface_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the unified daily NDX market, curve, volatility, and regime table."""
    spot = spot_df.sort_values("date").copy()
    dy = dividend_df.sort_values("date")[["date", "rate", "q", "is_zero_clamped"]].rename(
        columns={"rate": "div_yield_pct", "is_zero_clamped": "div_is_zero_clamped"}
    )
    rates = build_constant_maturity_rates(zero_curve_df)
    surf = build_vol_surface_daily_features(vol_surface_df)
    rv = compute_realized_vol_estimators(spot, windows=(5, 10, 21, 63, 126, 252))

    # Drop duplicate columns from rv before merging onto spot
    rv_cols = [c for c in rv.columns if c not in ("close", "log_return")]
    df = (
        spot.merge(dy, on="date", how="left")
        .merge(rates, on="date", how="left")
        .merge(rv[rv_cols], on="date", how="left")
        .merge(surf, on="date", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Strictly forward-filled only for regime ranking on the 17 missing 2020 surface days
    # (raw atm_iv_30d keeps its NaNs untouched!).
    atm30_clean = df["atm_iv_30d"].ffill()

    # Historical / trailing volatility ratios & trends
    df["rv_ratio_21_63"] = df["rv_cc_21d"] / df["rv_cc_63d"]
    df["rv_yz_minus_cc_21d"] = df["rv_yz_21d"] - df["rv_cc_21d"]
    df["iv_trend_5d"] = df["atm_iv_30d"] - df["atm_iv_30d"].shift(5)
    df["iv_trend_21d"] = df["atm_iv_30d"] - df["atm_iv_30d"].shift(21)

    # Variance Risk Premium (trailing vs ex-post clearly distinguished!)
    df["vrp_trailing_vol_30d"] = df["atm_iv_30d"] - df["rv_cc_21d"]
    df["vrp_trailing_vol_yz_30d"] = df["atm_iv_30d"] - df["rv_yz_21d"]
    df["vrp_trailing_var_30d"] = df["atm_iv_30d"] ** 2 - df["rv_cc_21d"] ** 2
    df["rv_expost_cc_21d"] = df["rv_cc_21d"].shift(-21)
    df["vrp_expost_vol_30d"] = df["atm_iv_30d"] - df["rv_expost_cc_21d"]
    df["vrp_expost_var_30d"] = df["atm_iv_30d"] ** 2 - df["rv_expost_cc_21d"] ** 2

    # Rolling 252d percentile rank of 30d ATM IV (zero lookahead; min 20 obs)
    df["iv_30d_pct_rank_252d"] = (
        atm30_clean.rolling(252, min_periods=20)
        .apply(lambda x: float(np.mean(x <= x[-1])), raw=True)
    )

    # Volatility regime labels:
    # 1) Static threshold regime (interpretable economic cutoffs)
    df["vol_regime_static"] = np.select(
        [
            df["atm_iv_30d"].isna(),
            df["atm_iv_30d"] < 0.18,
            df["atm_iv_30d"] < 0.25,
            df["atm_iv_30d"] < 0.35,
        ],
        ["missing", "low", "normal", "elevated"],
        default="stress",
    )

    # 2) Trailing percentile regime (no lookahead)
    pr = df["iv_30d_pct_rank_252d"]
    df["vol_regime_trailing"] = np.select(
        [
            pr.isna(),
            (pr >= 0.90) | (atm30_clean >= 0.35),
            pr >= 0.67,
            pr >= 0.33,
        ],
        ["warmup", "crisis", "high", "normal"],
        default="low",
    )

    # Term structure inversion flag (backwardation: 30d IV > 91d IV)
    df["is_term_inverted"] = df["atm_iv_30d"] > df["atm_iv_91d"]

    return df
