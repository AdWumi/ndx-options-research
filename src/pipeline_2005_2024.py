"""Cleaning, integration, and feature-engineering pipeline for 2005-2024 NDX OptionMetrics.

Writes strictly to:
  - data/processed_2005_2024/
  - results/tables_2005_2024/
Leaves existing 2020-2024 data/raw/, data/processed/, and results/tables/ untouched.

Encodes all verified 2005-2024 data-quality findings (non-destructively; ZERO rows dropped):
  1. forward_curve_2020_2024 uses DD/MM/YYYY; 2005-2019 use YYYY-MM-DD (explicit parsing).
  2. dividend_yield CSVs are unsorted; 87 exact-zero rows (49 in 2008, 38 in 2020) flagged.
  3. zero_curve changes tenor grid on 2021-12-08 (44-48 pts -> 11 pts), has 26 raw carry-forward
     stale days, includes 2 extra non-equity dates (2012-10-29/30 Hurricane Sandy), and is
     missing 2007-11-12 (Veterans Day) — forward-filled from 2007-11-09 ONLY during integration
     with zc_is_missing_date_ffilled=True (raw zero_curve.parquet keeps all 5,034 dates untouched).
  4. spot_daily has open=0 on 1,026 days (2005-2007 + 2008-01 + 269 days in 2014-2018 where
     open=high=low=0) and 6 days in 2008 with open outside [low, high]. Range-based RV estimators
     mask non-positive OHLC to NaN (never fabricate fake open=close bars).
  5. forward_curve has 2 rows with 1e-6 scaling corruption (2010-08-19/2010-08-21/AM=1 and
     2012-04-04/2012-04-05/AM=1; 208 option rows). Raw ForwardPrice is preserved untouched and
     flagged via is_forward_scale_anomaly / flag_forward_scale_anomaly; forward-derived moneyness
     and basis columns are set to NaN on those 208 rows to prevent +14 log-moneyness poison.
  6. option_quotes spans legacy OPRA symbols (symbol_flag=0, 828,963 rows, 2005-2010) and OSI
     symbols (symbol_flag=1, 28,508,997 rows, 2010-2024). Root uses raw `root` column for legacy
     and symbol.split()[0] for OSI; symbol_flag, suffix, and div_convention are preserved.
  7. Exact 3-column join (date, exdate, am_settlement) across 5,238 shared AM/PM expiry pairs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.calculations import interpolate_zero_rate
from src.features import CM_TENORS, build_constant_maturity_rates, build_vol_surface_daily_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_2005_2024"
OUT_DIR = PROJECT_ROOT / "data" / "processed_2005_2024"
TABLES_DIR = PROJECT_ROOT / "results" / "tables_2005_2024"

ZERO_CURVE_REGIME_BREAK = pd.Timestamp("2021-12-08")

OPTION_PRICES_SCHEMA = pa.schema(
    [
        # Core 27 OptionMetrics columns matching data/processed/option_prices.parquet
        ("secid", pa.int32()),
        ("date", pa.timestamp("ns")),
        ("symbol", pa.string()),
        ("exdate", pa.timestamp("ns")),
        ("last_date", pa.timestamp("ns")),
        ("cp_flag", pa.string()),
        ("strike_price", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_offer", pa.float64()),
        ("volume", pa.int64()),
        ("open_interest", pa.int64()),
        ("impl_volatility", pa.float64()),
        ("delta", pa.float64()),
        ("gamma", pa.float64()),
        ("vega", pa.float64()),
        ("theta", pa.float64()),
        ("optionid", pa.int64()),
        ("cfadj", pa.int32()),
        ("am_settlement", pa.int8()),
        ("contract_size", pa.int32()),
        ("ss_flag", pa.int8()),
        ("forward_price", pa.float64()),
        ("expiry_indicator", pa.string()),
        ("index_flag", pa.int8()),
        ("issuer", pa.string()),
        ("exercise_style", pa.string()),
        ("am_set_flag", pa.string()),
        # Added informative 2005-2024 OptionMetrics columns
        ("symbol_flag", pa.int8()),
        ("suffix", pa.string()),
        ("div_convention", pa.string()),
        # Standardized & joined variables
        ("strike", pa.float64()),
        ("option_type", pa.string()),
        ("root", pa.string()),
        ("dte", pa.int32()),
        ("mid", pa.float64()),
        ("spread", pa.float64()),
        ("rel_spread", pa.float64()),
        ("forward_price_om", pa.float64()),
        ("log_moneyness", pa.float64()),
        # Non-destructive quality flags (first 8 identical to 2020-2024 pipeline)
        ("flag_neg_bid_or_offer", pa.bool_()),
        ("flag_ask_le_bid", pa.bool_()),
        ("flag_zero_bid", pa.bool_()),
        ("flag_missing_iv", pa.bool_()),
        ("flag_neg_volume_or_oi", pa.bool_()),
        ("flag_exdate_before_date", pa.bool_()),
        ("flag_dup_option_date", pa.bool_()),
        ("flag_any_quality_issue", pa.bool_()),
        ("flag_forward_scale_anomaly", pa.bool_()),
    ]
)

OPTION_PRICES_COLS = [f.name for f in OPTION_PRICES_SCHEMA]

RESEARCH_SCHEMA = pa.schema(
    [
        # Keys & original contract/quote identifiers
        ("secid", pa.int32()),
        ("date", pa.timestamp("ns")),
        ("exdate", pa.timestamp("ns")),
        ("optionid", pa.int64()),
        ("symbol", pa.string()),
        ("symbol_flag", pa.int8()),
        ("suffix", pa.string()),
        ("div_convention", pa.string()),
        ("root", pa.string()),
        ("cp_flag", pa.string()),
        ("option_type", pa.string()),
        ("am_settlement", pa.int8()),
        ("am_set_flag", pa.string()),
        ("expiry_indicator", pa.string()),
        ("exercise_style", pa.string()),
        ("ss_flag", pa.int8()),
        ("contract_size", pa.int32()),
        ("strike_price", pa.float64()),
        ("strike", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_offer", pa.float64()),
        ("volume", pa.int64()),
        ("open_interest", pa.int64()),
        ("last_date", pa.timestamp("ns")),
        # Integrated market context
        ("spot_close", pa.float64()),
        ("spot_log_return", pa.float64()),
        ("spot_is_ohl_missing", pa.bool_()),
        ("forward_price_om", pa.float64()),
        ("has_both_am_pm", pa.bool_()),
        ("r_interp", pa.float64()),
        ("discount_factor", pa.float64()),
        ("q", pa.float64()),
        ("div_is_zero_clamped", pa.bool_()),
        ("curve_regime", pa.string()),
        ("zc_is_stale_repeat", pa.bool_()),
        ("zc_is_missing_date_ffilled", pa.bool_()),
        ("is_rate_extrapolated", pa.bool_()),
        ("f_curve", pa.float64()),
        ("fwd_basis_pts", pa.float64()),
        ("fwd_basis_bps", pa.float64()),
        ("is_holiday_shifted_am", pa.bool_()),
        # Time to expiration & moneyness
        ("dte", pa.int32()),
        ("eff_days", pa.float64()),
        ("t_years", pa.float64()),
        ("sqrt_t", pa.float64()),
        ("forward_moneyness", pa.float64()),
        ("spot_moneyness", pa.float64()),
        ("log_moneyness", pa.float64()),
        ("abs_log_moneyness", pa.float64()),
        ("std_moneyness", pa.float64()),
        ("is_otm", pa.bool_()),
        # Option prices & bid-ask spreads
        ("mid", pa.float64()),
        ("spread", pa.float64()),
        ("rel_spread", pa.float64()),
        ("spread_bps_spot", pa.float64()),
        ("mid_pct_spot", pa.float64()),
        ("intrinsic_value", pa.float64()),
        ("time_value", pa.float64()),
        # Implied, realized & historical volatility + regimes
        ("impl_volatility", pa.float64()),
        ("total_variance", pa.float64()),
        ("atm_iv_30d", pa.float64()),
        ("iv_minus_atm30", pa.float64()),
        ("iv_ratio_atm30", pa.float64()),
        ("rv_cc_21d", pa.float64()),
        ("rv_cc_63d", pa.float64()),
        ("rv_cc_252d", pa.float64()),
        ("rv_yz_21d", pa.float64()),
        ("rv_gk_21d", pa.float64()),
        ("iv_minus_rv21", pa.float64()),
        ("iv_var_spread_21", pa.float64()),
        ("vrp_trailing_vol_30d", pa.float64()),
        ("iv_30d_pct_rank_252d", pa.float64()),
        ("vol_regime_trailing", pa.string()),
        ("vol_regime_static", pa.string()),
        # Liquidity measures
        ("vol_to_oi", pa.float64()),
        ("dollar_volume", pa.float64()),
        ("dollar_oi", pa.float64()),
        ("has_volume", pa.bool_()),
        ("has_oi", pa.bool_()),
        ("days_since_last_trade", pa.float64()),
        ("log_rel_spread", pa.float64()),
        # Greeks & exact 1-trading-day changes (same optionid)
        ("delta", pa.float64()),
        ("gamma", pa.float64()),
        ("vega", pa.float64()),
        ("theta", pa.float64()),
        ("dollar_gamma_1pct", pa.float64()),
        ("vega_per_spread", pa.float64()),
        ("d_iv", pa.float64()),
        ("d_delta", pa.float64()),
        ("d_gamma", pa.float64()),
        ("d_vega", pa.float64()),
        ("d_theta", pa.float64()),
        ("d_mid", pa.float64()),
        # Non-destructive quality flags
        ("flag_neg_bid_or_offer", pa.bool_()),
        ("flag_ask_le_bid", pa.bool_()),
        ("flag_zero_bid", pa.bool_()),
        ("flag_missing_iv", pa.bool_()),
        ("flag_neg_volume_or_oi", pa.bool_()),
        ("flag_exdate_before_date", pa.bool_()),
        ("flag_dup_option_date", pa.bool_()),
        ("flag_any_quality_issue", pa.bool_()),
        ("flag_forward_scale_anomaly", pa.bool_()),
    ]
)

RESEARCH_COLS = [f.name for f in RESEARCH_SCHEMA]

RAW_OPTION_USECOLS = [
    "secid",
    "date",
    "symbol",
    "symbol_flag",
    "exdate",
    "last_date",
    "cp_flag",
    "strike_price",
    "best_bid",
    "best_offer",
    "volume",
    "open_interest",
    "impl_volatility",
    "delta",
    "gamma",
    "vega",
    "theta",
    "optionid",
    "cfadj",
    "am_settlement",
    "contract_size",
    "ss_flag",
    "forward_price",
    "expiry_indicator",
    "root",
    "suffix",
    "index_flag",
    "issuer",
    "div_convention",
    "exercise_style",
    "am_set_flag",
]


RAW_COMBINED_FILES: dict[str, Path] = {
    "security_history": RAW_DIR / "NDX_Security_Name_History_1996_2012.csv",
    "spot_daily": RAW_DIR / "NDX_Security_Prices_2005_2024.csv",
    "dividend_yield": RAW_DIR / "NDX_Index_Dividend_Yield_2005_2024.csv",
    "zero_curve": RAW_DIR / "NDX_Zero_Coupon_Yield_Curve_2005_2024.csv",
    "forward_curve": RAW_DIR / "NDX_Forward_Price_2005_2024.csv",
    "vol_surface_std": RAW_DIR / "NDX_Volatility_Surface_2005_2024.csv",
    "option_quotes": RAW_DIR / "NDX_Options_Prices_2005_2024.csv",
}


def _table_files(table: str) -> list[Path]:
    combined = RAW_COMBINED_FILES[table]
    if combined.exists():
        return [combined]
    return sorted((RAW_DIR / table).glob("*.csv"))


def _parse_dates_explicit(s: pd.Series) -> pd.Series:
    sample = s.dropna().astype(str).head(50)
    if sample.str.contains("/", regex=False).any():
        return pd.to_datetime(s, format="%d/%m/%Y", errors="raise")
    return pd.to_datetime(s, format="%Y-%m-%d", errors="raise")


def clean_small_tables() -> dict[str, pd.DataFrame]:
    """Load, parse, sort, flag (non-destructively), and write the 6 reference Parquet tables."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. security_history
    sec = pd.read_csv(_table_files("security_history")[0])
    sec["effect_date"] = _parse_dates_explicit(sec["effect_date"])
    sec = sec.sort_values(["secid", "effect_date"]).reset_index(drop=True)

    # 2. spot_daily (preserve raw OHLC; add non-destructive missing/inconsistent OHLC flags)
    spot = pd.concat([pd.read_csv(p) for p in _table_files("spot_daily")], ignore_index=True)
    spot["date"] = _parse_dates_explicit(spot["date"])
    spot = spot.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    spot = spot[["date", "open", "high", "low", "close", "return"]].copy()
    spot["log_return"] = np.log(spot["close"] / spot["close"].shift(1))
    spot["is_open_missing"] = spot["open"] <= 0
    spot["is_ohl_missing"] = (spot["open"] <= 0) | (spot["high"] <= 0) | (spot["low"] <= 0)
    spot["is_ohlc_inconsistent"] = (~spot["is_ohl_missing"]) & (
        (spot["low"] > spot["high"])
        | (spot["open"] < spot["low"])
        | (spot["open"] > spot["high"])
        | (spot["close"] < spot["low"])
        | (spot["close"] > spot["high"])
    )

    # 3. dividend_yield (unsorted raw CSVs -> sort by date)
    dy = pd.concat([pd.read_csv(p) for p in _table_files("dividend_yield")], ignore_index=True)
    dy["date"] = _parse_dates_explicit(dy["date"])
    dy = dy.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    dy["q"] = dy["rate"] / 100.0
    dy["is_zero_clamped"] = dy["rate"] == 0.0
    dy = dy[["date", "rate", "q", "is_zero_clamped"]].copy()

    # 4. zero_curve (preserve all 5,034 dates including Sandy 2012-10-29/30)
    zc = pd.concat([pd.read_csv(p) for p in _table_files("zero_curve")], ignore_index=True)
    zc["date"] = _parse_dates_explicit(zc["date"])
    zc["days"] = zc["days"].astype("int32")
    zc = zc.sort_values(["date", "days"]).drop_duplicates(subset=["date", "days"]).reset_index(drop=True)
    zc["r"] = zc["rate"] / 100.0
    zc["t_years"] = zc["days"] / 365.0
    zc["log_df"] = -zc["r"] * zc["t_years"]
    zc["curve_regime"] = np.where(zc["date"] < ZERO_CURVE_REGIME_BREAK, "pre_2021_12_08", "post_2021_12_08")
    sig = (
        zc.assign(_pair=zc["days"].astype(str) + ":" + zc["rate"].round(6).astype(str))
        .groupby("date", sort=True)["_pair"]
        .agg("|".join)
    )
    stale_dates = set(sig.index[sig == sig.shift(1)])
    zc["is_stale_repeat"] = zc["date"].isin(stale_dates)
    zc = zc[["date", "days", "rate", "r", "t_years", "log_df", "curve_regime", "is_stale_repeat"]].copy()

    # 5. forward_curve (explicit DD/MM/YYYY handling for 2020-2024; flag 1e-6 scale anomalies)
    fwd_parts = []
    for p in _table_files("forward_curve"):
        df = pd.read_csv(p)
        df["date"] = _parse_dates_explicit(df["date"])
        df["expiration"] = _parse_dates_explicit(df["expiration"])
        fwd_parts.append(df)
    fwd = pd.concat(fwd_parts, ignore_index=True)
    fwd = fwd.rename(
        columns={
            "expiration": "exdate",
            "AMSettlement": "am_settlement",
            "ForwardPrice": "forward_price",
        }
    )
    fwd["am_settlement"] = fwd["am_settlement"].astype("int8")
    fwd = fwd.sort_values(["date", "exdate", "am_settlement"]).reset_index(drop=True)
    dups = int(fwd.duplicated(subset=["date", "exdate", "am_settlement"]).sum())
    if dups > 0:
        raise ValueError(f"forward_curve has {dups} duplicate (date, exdate, am_settlement) keys.")
    n_am = fwd.groupby(["date", "exdate"])["am_settlement"].transform("nunique")
    fwd["has_both_am_pm"] = n_am > 1
    fwd["dte"] = (fwd["exdate"] - fwd["date"]).dt.days.astype("int32")
    spot_map = spot.set_index("date")["close"]
    ratio = fwd["forward_price"] / fwd["date"].map(spot_map)
    fwd["is_forward_scale_anomaly"] = (ratio < 0.5) | (ratio > 2.0) | ratio.isna()
    fwd = fwd[
        ["date", "exdate", "dte", "am_settlement", "forward_price", "has_both_am_pm", "is_forward_scale_anomaly"]
    ].copy()

    # 6. vol_surface_std
    vs = pd.concat([pd.read_csv(p) for p in _table_files("vol_surface_std")], ignore_index=True)
    vs["date"] = _parse_dates_explicit(vs["date"])
    vs["days"] = vs["days"].astype("int32")
    vs["delta"] = vs["delta"].astype("int16")
    vs = vs.sort_values(["date", "days", "cp_flag", "delta"]).reset_index(drop=True)
    vs["is_null_iv"] = vs["impl_volatility"].isna()
    vs = vs[
        [
            "date",
            "days",
            "delta",
            "cp_flag",
            "impl_volatility",
            "impl_strike",
            "impl_premium",
            "dispersion",
            "is_null_iv",
        ]
    ].copy()

    tables = {
        "security_history": sec,
        "spot_daily": spot,
        "dividend_yield": dy,
        "zero_curve": zc,
        "forward_curve": fwd,
        "vol_surface_std": vs,
    }

    summary: dict[str, Any] = {}
    for name, df in tables.items():
        path = OUT_DIR / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="snappy")
        summary[name] = {
            "rows": int(len(df)),
            "cols": list(df.columns),
            "size_kb": round(path.stat().st_size / 1024.0, 2),
            "path": str(path),
        }
        print(f"[{name}] wrote {len(df):,} rows ({summary[name]['size_kb']:.1f} KB) -> {path.name}", flush=True)

    summary["checks"] = {
        "spot_dates": int(spot["date"].nunique()),
        "spot_open_missing_days": int(spot["is_open_missing"].sum()),
        "spot_ohl_missing_days": int(spot["is_ohl_missing"].sum()),
        "spot_ohlc_inconsistent_days": int(spot["is_ohlc_inconsistent"].sum()),
        "dividend_zero_clamped_rows": int(dy["is_zero_clamped"].sum()),
        "dividend_zero_clamped_by_year": {
            str(k): int(v) for k, v in dy.loc[dy["is_zero_clamped"], "date"].dt.year.value_counts().sort_index().items()
        },
        "zero_curve_unique_dates": int(zc["date"].nunique()),
        "zero_curve_stale_repeat_days": int(zc.loc[zc["is_stale_repeat"], "date"].nunique()),
        "zero_curve_pre_break_days": int(zc.loc[zc["curve_regime"] == "pre_2021_12_08", "date"].nunique()),
        "zero_curve_post_break_days": int(zc.loc[zc["curve_regime"] == "post_2021_12_08", "date"].nunique()),
        "forward_shared_am_pm_rows": int(fwd["has_both_am_pm"].sum()),
        "forward_scale_anomaly_rows": int(fwd["is_forward_scale_anomaly"].sum()),
        "forward_scale_anomaly_details": fwd.loc[
            fwd["is_forward_scale_anomaly"], ["date", "exdate", "am_settlement", "forward_price"]
        ]
        .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"), exdate=lambda d: d["exdate"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
        "vol_surface_null_iv_rows": int(vs["is_null_iv"].sum()),
    }
    (TABLES_DIR / "cleaning_summary_2005_2024.json").write_text(json.dumps(summary, indent=2))
    print(f"[saved] {TABLES_DIR / 'cleaning_summary_2005_2024.json'}", flush=True)
    return tables


def _dup_flags_vectorized(
    d_str: pd.Series,
    optionids: np.ndarray,
    seen_by_date: dict[str, set[int]],
) -> np.ndarray:
    active_dates = set(d_str.unique())
    for old_d in [k for k in seen_by_date if k not in active_dates]:
        del seen_by_date[old_d]

    flags = np.zeros(len(optionids), dtype=bool)
    temp = pd.DataFrame({"_d": d_str.to_numpy(), "_o": optionids})
    for dv, grp in temp.groupby("_d", sort=False):
        seen = seen_by_date.setdefault(dv, set())
        idxs = grp.index.to_numpy()
        oids = grp["_o"].to_numpy()
        dup_within = grp["_o"].duplicated(keep="first").to_numpy()
        if dup_within.any():
            flags[idxs[dup_within]] = True
        if seen:
            for pos, oid in zip(idxs[~dup_within], oids[~dup_within]):
                oi = int(oid)
                if oi in seen:
                    flags[pos] = True
                else:
                    seen.add(oi)
        else:
            seen.update(oids[~dup_within].tolist())
    return flags


def build_option_prices_parquet(chunksize: int = 500_000) -> dict[str, Any]:
    """Stream all 4 option_quotes CSVs (2005-2024) into processed_2005_2024/option_prices.parquet."""
    t0 = time.time()
    out_path = OUT_DIR / "option_prices.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    fwd = pd.read_parquet(OUT_DIR / "forward_curve.parquet")[
        ["date", "exdate", "am_settlement", "forward_price", "is_forward_scale_anomaly"]
    ].rename(columns={"forward_price": "forward_price_om"})

    writer: pq.ParquetWriter | None = None
    seen_by_date: dict[str, set[int]] = {}
    stats = {
        "rows_total": 0,
        "flag_neg_bid_or_offer": 0,
        "flag_ask_le_bid": 0,
        "flag_zero_bid": 0,
        "flag_missing_iv": 0,
        "flag_neg_volume_or_oi": 0,
        "flag_exdate_before_date": 0,
        "flag_dup_option_date": 0,
        "flag_any_quality_issue": 0,
        "flag_forward_scale_anomaly": 0,
        "forward_price_om_nulls": 0,
        "chunks_written": 0,
    }
    strike_scale_check = {"min_raw": float("inf"), "max_raw": float("-inf")}
    iv_check = {"min": float("inf"), "max": float("-inf")}

    try:
        for csv_path in _table_files("option_quotes"):
            for chunk in pd.read_csv(
                csv_path,
                usecols=RAW_OPTION_USECOLS,
                chunksize=chunksize,
                low_memory=False,
            ):
                df = chunk.copy()
                d_str = df["date"].astype(str)

                df["secid"] = df["secid"].astype("int32")
                df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
                df["exdate"] = pd.to_datetime(df["exdate"], format="%Y-%m-%d")
                df["last_date"] = pd.to_datetime(df["last_date"], format="%Y-%m-%d", errors="coerce")
                df["symbol"] = df["symbol"].astype(str)
                df["symbol_flag"] = df["symbol_flag"].astype("int8")
                raw_root = df["root"].fillna("").astype(str)
                df["suffix"] = df["suffix"].fillna("").astype(str)
                df["div_convention"] = df["div_convention"].fillna("").astype(str)
                df["cp_flag"] = df["cp_flag"].astype(str)
                df["strike_price"] = df["strike_price"].astype("float64")
                df["best_bid"] = df["best_bid"].astype("float64")
                df["best_offer"] = df["best_offer"].astype("float64")
                df["volume"] = df["volume"].astype("int64")
                df["open_interest"] = df["open_interest"].astype("int64")
                df["impl_volatility"] = df["impl_volatility"].astype("float64")
                df["delta"] = df["delta"].astype("float64")
                df["gamma"] = df["gamma"].astype("float64")
                df["vega"] = df["vega"].astype("float64")
                df["theta"] = df["theta"].astype("float64")
                df["optionid"] = df["optionid"].astype("int64")
                df["cfadj"] = df["cfadj"].astype("int32")
                df["am_settlement"] = df["am_settlement"].astype("int8")
                df["contract_size"] = df["contract_size"].astype("int32")
                df["ss_flag"] = df["ss_flag"].astype("int8")
                df["forward_price"] = df["forward_price"].astype("float64")
                df["expiry_indicator"] = df["expiry_indicator"].fillna("").astype(str)
                df["index_flag"] = df["index_flag"].astype("int8")
                df["issuer"] = df["issuer"].astype(str)
                df["exercise_style"] = df["exercise_style"].astype(str)
                df["am_set_flag"] = df["am_set_flag"].astype("object")
                df.loc[df["am_set_flag"].isna(), "am_set_flag"] = None

                # Standardized columns
                df["strike"] = df["strike_price"] / 1000.0
                df["option_type"] = df["cp_flag"].map({"C": "call", "P": "put"})
                # Legacy OPRA (symbol_flag==0) uses OptionMetrics raw `root`; OSI (symbol_flag==1) uses symbol prefix.
                osi_root = df["symbol"].str.split().str[0]
                df["root"] = np.where(df["symbol_flag"] == 1, osi_root, raw_root)
                df["dte"] = (df["exdate"] - df["date"]).dt.days.astype("int32")
                df["mid"] = 0.5 * (df["best_bid"] + df["best_offer"])
                df["spread"] = df["best_offer"] - df["best_bid"]
                df["rel_spread"] = np.where(df["mid"] > 0, df["spread"] / df["mid"], np.nan)

                # Exact 3-column join for OptionMetrics forward price
                df = df.merge(fwd, on=["date", "exdate", "am_settlement"], how="left")
                df["flag_forward_scale_anomaly"] = df["is_forward_scale_anomaly"].fillna(False).astype(bool)
                df.drop(columns=["is_forward_scale_anomaly"], inplace=True)
                valid_fwd = (~df["flag_forward_scale_anomaly"]) & (df["forward_price_om"] > 0) & (df["strike"] > 0)
                df["log_moneyness"] = np.where(
                    valid_fwd,
                    np.log(df["strike"] / df["forward_price_om"]),
                    np.nan,
                )

                # 7 core non-destructive quality flags (identical definition to 2020-2024 pipeline)
                df["flag_neg_bid_or_offer"] = (df["best_bid"] < 0) | (df["best_offer"] < 0)
                df["flag_ask_le_bid"] = df["best_offer"] <= df["best_bid"]
                df["flag_zero_bid"] = df["best_bid"] == 0
                df["flag_missing_iv"] = df["impl_volatility"].isna()
                df["flag_neg_volume_or_oi"] = (df["volume"] < 0) | (df["open_interest"] < 0)
                df["flag_exdate_before_date"] = df["exdate"] < df["date"]
                df["flag_dup_option_date"] = _dup_flags_vectorized(
                    d_str, df["optionid"].to_numpy(dtype=np.int64), seen_by_date
                )
                df["flag_any_quality_issue"] = (
                    df["flag_neg_bid_or_offer"]
                    | df["flag_ask_le_bid"]
                    | df["flag_zero_bid"]
                    | df["flag_missing_iv"]
                    | df["flag_neg_volume_or_oi"]
                    | df["flag_exdate_before_date"]
                    | df["flag_dup_option_date"]
                )

                stats["rows_total"] += len(df)
                stats["forward_price_om_nulls"] += int(df["forward_price_om"].isna().sum())
                for col in (
                    "flag_neg_bid_or_offer",
                    "flag_ask_le_bid",
                    "flag_zero_bid",
                    "flag_missing_iv",
                    "flag_neg_volume_or_oi",
                    "flag_exdate_before_date",
                    "flag_dup_option_date",
                    "flag_any_quality_issue",
                    "flag_forward_scale_anomaly",
                ):
                    stats[col] += int(df[col].sum())

                strike_scale_check["min_raw"] = min(strike_scale_check["min_raw"], float(df["strike_price"].min()))
                strike_scale_check["max_raw"] = max(strike_scale_check["max_raw"], float(df["strike_price"].max()))
                iv_valid = df["impl_volatility"].dropna()
                if not iv_valid.empty:
                    iv_check["min"] = min(iv_check["min"], float(iv_valid.min()))
                    iv_check["max"] = max(iv_check["max"], float(iv_valid.max()))

                table = pa.Table.from_pandas(
                    df[OPTION_PRICES_COLS],
                    schema=OPTION_PRICES_SCHEMA,
                    preserve_index=False,
                )
                if writer is None:
                    writer = pq.ParquetWriter(tmp_path, OPTION_PRICES_SCHEMA, compression="snappy")
                writer.write_table(table)
                stats["chunks_written"] += 1
                print(
                    f"[option_prices] {csv_path.name} chunk {stats['chunks_written']}: "
                    f"{stats['rows_total']:,} rows written",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.close()

    if out_path.exists():
        out_path.unlink()
    tmp_path.replace(out_path)

    total = stats["rows_total"]
    flag_rows = []
    for col in (
        "flag_neg_bid_or_offer",
        "flag_ask_le_bid",
        "flag_zero_bid",
        "flag_missing_iv",
        "flag_neg_volume_or_oi",
        "flag_exdate_before_date",
        "flag_dup_option_date",
        "flag_any_quality_issue",
        "flag_forward_scale_anomaly",
    ):
        cnt = stats[col]
        flag_rows.append({"flag": col, "count": cnt, "pct_of_total": round(100.0 * cnt / total, 5) if total else 0.0})

    size_mb = out_path.stat().st_size / (1024**2)
    report = {
        "output_path": str(out_path),
        "file_size_mb": round(size_mb, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "columns": OPTION_PRICES_COLS,
        "num_columns": len(OPTION_PRICES_COLS),
        "strike_scale_check": strike_scale_check,
        "iv_range_check": iv_check,
        "stats": stats,
        "flag_summary": flag_rows,
    }
    out_json = TABLES_DIR / "option_prices_quality_flags_2005_2024.json"
    out_csv = TABLES_DIR / "option_prices_quality_flags_2005_2024.csv"
    out_json.write_text(json.dumps(report, indent=2))
    pd.DataFrame(flag_rows).to_csv(out_csv, index=False)
    print(f"[saved] {out_path} ({size_mb:.1f} MB, {total:,} rows in {report['elapsed_s']}s)", flush=True)
    return report


def _compute_rv_safe(spot_df: pd.DataFrame, windows: tuple[int, ...] = (5, 10, 21, 63, 126, 252)) -> pd.DataFrame:
    """Compute CC, Parkinson, Garman-Klass, and Yang-Zhang RVs safely masking non-positive OHLC to NaN."""
    s = spot_df.sort_values("date").copy()
    o = s["open"].where(s["open"] > 0, np.nan)
    h = s["high"].where(s["high"] > 0, np.nan)
    l = s["low"].where(s["low"] > 0, np.nan)
    c = s["close"]
    c_prev = c.shift(1)

    log_cc = np.log(c / c_prev)
    log_oc = np.log(o / c_prev)
    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    log_ho = np.log(h / o)
    log_lo = np.log(l / o)
    log_hc = np.log(h / c)
    log_lc = np.log(l / c)

    pk_var = (log_hl**2) / (4.0 * np.log(2.0))
    gk_var = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
    rs_var = log_ho * log_hc + log_lo * log_lc

    out = pd.DataFrame({"date": s["date"]})
    ann = 252.0
    for w in windows:
        k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0))
        yz_var = (
            log_oc.rolling(w).var(ddof=1)
            + k * log_co.rolling(w).var(ddof=1)
            + (1.0 - k) * rs_var.rolling(w).mean()
        )
        out[f"rv_cc_{w}d"] = np.sqrt(ann * log_cc.rolling(w).var(ddof=1))
        out[f"rv_pk_{w}d"] = np.sqrt(ann * pk_var.rolling(w).mean())
        gk_mean = gk_var.rolling(w).mean()
        out[f"rv_gk_{w}d"] = np.where(gk_mean.notna(), np.sqrt(ann * np.maximum(gk_mean, 0.0)), np.nan)
        out[f"rv_yz_{w}d"] = np.where(yz_var.notna(), np.sqrt(ann * np.maximum(yz_var, 0.0)), np.nan)
    return out


def _build_daily_features_2005_2024(
    spot: pd.DataFrame,
    dy: pd.DataFrame,
    zc: pd.DataFrame,
    vs: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, str, bool, bool]], list[str]]:
    """Build daily features with safe forward-fill of any missing zero-curve trading dates."""
    spot_s = spot.sort_values("date").copy()
    spot_dates = sorted(spot_s["date"].unique())
    zc_dates_set = set(zc["date"].unique())
    missing_zc_dates = [d for d in spot_dates if d not in zc_dates_set]

    # Build lookup map with explicit forward-fill ONLY for missing trading dates (e.g. 2007-11-12)
    raw_curves = {
        dt: (
            g["days"].to_numpy(dtype=float),
            g["log_df"].to_numpy(dtype=float),
            str(g["curve_regime"].iloc[0]),
            bool(g["is_stale_repeat"].iloc[0]),
        )
        for dt, g in zc.sort_values(["date", "days"]).groupby("date", sort=True)
    }
    sorted_raw_zc_dates = sorted(raw_curves.keys())

    curves_lookup: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, str, bool, bool]] = {}
    zc_ffill_rows = []
    for dt in spot_dates:
        if dt in raw_curves:
            d_g, ldf_g, reg, stale = raw_curves[dt]
            curves_lookup[dt] = (d_g, ldf_g, reg, stale, False)
        else:
            prev_candidates = [d for d in sorted_raw_zc_dates if d < dt]
            if not prev_candidates:
                raise ValueError(f"No prior zero_curve date available to forward-fill {dt}")
            src_dt = prev_candidates[-1]
            d_g, ldf_g, reg, _ = raw_curves[src_dt]
            curves_lookup[dt] = (d_g, ldf_g, reg, False, True)
            # Materialize row for constant-maturity rates table
            tmp_g = zc[zc["date"] == src_dt].copy()
            tmp_g["date"] = dt
            tmp_g["is_stale_repeat"] = False
            zc_ffill_rows.append(tmp_g)

    zc_for_cm = pd.concat([zc[zc["date"].isin(spot_dates)]] + zc_ffill_rows, ignore_index=True)
    rates = build_constant_maturity_rates(zc_for_cm)
    rates["zc_is_missing_date_ffilled"] = rates["date"].isin(set(missing_zc_dates))

    dy_s = dy.sort_values("date")[["date", "rate", "q", "is_zero_clamped"]].rename(
        columns={"rate": "div_yield_pct", "is_zero_clamped": "div_is_zero_clamped"}
    )
    surf = build_vol_surface_daily_features(vs)
    rv = _compute_rv_safe(spot_s)

    df = (
        spot_s.merge(dy_s, on="date", how="left")
        .merge(rates, on="date", how="left")
        .merge(rv, on="date", how="left")
        .merge(surf, on="date", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    atm30_clean = df["atm_iv_30d"].ffill()
    df["rv_ratio_21_63"] = df["rv_cc_21d"] / df["rv_cc_63d"]
    df["rv_yz_minus_cc_21d"] = df["rv_yz_21d"] - df["rv_cc_21d"]
    df["iv_trend_5d"] = df["atm_iv_30d"] - df["atm_iv_30d"].shift(5)
    df["iv_trend_21d"] = df["atm_iv_30d"] - df["atm_iv_30d"].shift(21)

    df["vrp_trailing_vol_30d"] = df["atm_iv_30d"] - df["rv_cc_21d"]
    df["vrp_trailing_vol_yz_30d"] = df["atm_iv_30d"] - df["rv_yz_21d"]
    df["vrp_trailing_var_30d"] = df["atm_iv_30d"] ** 2 - df["rv_cc_21d"] ** 2
    df["rv_expost_cc_21d"] = df["rv_cc_21d"].shift(-21)
    df["vrp_expost_vol_30d"] = df["atm_iv_30d"] - df["rv_expost_cc_21d"]
    df["vrp_expost_var_30d"] = df["atm_iv_30d"] ** 2 - df["rv_expost_cc_21d"] ** 2

    df["iv_30d_pct_rank_252d"] = (
        atm30_clean.rolling(252, min_periods=20).apply(lambda x: float(np.mean(x <= x[-1])), raw=True)
    )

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
    df["is_term_inverted"] = df["atm_iv_30d"] > df["atm_iv_91d"]

    missing_str = [d.strftime("%Y-%m-%d") for d in missing_zc_dates]
    return df, curves_lookup, missing_str


def _compute_day_changes(
    day_df: pd.DataFrame,
    prev_day_df: pd.DataFrame | None,
    is_consecutive: bool,
) -> dict[str, np.ndarray]:
    n = len(day_df)
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in ("d_iv", "d_delta", "d_gamma", "d_vega", "d_theta", "d_mid")}
    if prev_day_df is None or not is_consecutive or prev_day_df.empty:
        return out
    prev_idx = prev_day_df.set_index("optionid")
    oids = day_df["optionid"]
    for src, dst in (
        ("impl_volatility", "d_iv"),
        ("delta", "d_delta"),
        ("gamma", "d_gamma"),
        ("vega", "d_vega"),
        ("theta", "d_theta"),
        ("mid", "d_mid"),
    ):
        prev_vals = oids.map(prev_idx[src]).to_numpy(dtype=np.float64)
        cur_vals = day_df[src].to_numpy(dtype=np.float64)
        out[dst] = cur_vals - prev_vals
    return out


def build_integrated_dataset(am_offset_days: float = 0.5) -> dict[str, Any]:
    """Build ndx_daily_features.parquet and ndx_options_research.parquet across 2005-2024."""
    t0 = time.time()
    print("[integrate] loading cleaned 2005-2024 reference Parquet tables...", flush=True)
    spot = pd.read_parquet(OUT_DIR / "spot_daily.parquet")
    dy = pd.read_parquet(OUT_DIR / "dividend_yield.parquet")
    zc = pd.read_parquet(OUT_DIR / "zero_curve.parquet")
    fwd = pd.read_parquet(OUT_DIR / "forward_curve.parquet")
    vs = pd.read_parquet(OUT_DIR / "vol_surface_std.parquet")

    daily, curves_lookup, missing_zc_dates = _build_daily_features_2005_2024(spot, dy, zc, vs)
    trading_dates = sorted(daily["date"].unique())
    date_to_idx = {dt: i for i, dt in enumerate(trading_dates)}

    fwd_lookup = fwd[["date", "exdate", "am_settlement", "has_both_am_pm"]]
    daily_join = daily[
        [
            "date",
            "close",
            "log_return",
            "is_ohl_missing",
            "q",
            "div_is_zero_clamped",
            "atm_iv_30d",
            "rv_cc_21d",
            "rv_cc_63d",
            "rv_cc_252d",
            "rv_yz_21d",
            "rv_gk_21d",
            "vrp_trailing_vol_30d",
            "iv_30d_pct_rank_252d",
            "vol_regime_trailing",
            "vol_regime_static",
        ]
    ].rename(
        columns={
            "close": "spot_close",
            "log_return": "spot_log_return",
            "is_ohl_missing": "spot_is_ohl_missing",
        }
    )

    input_cols = [
        "secid",
        "date",
        "exdate",
        "optionid",
        "symbol",
        "symbol_flag",
        "suffix",
        "div_convention",
        "root",
        "cp_flag",
        "option_type",
        "am_settlement",
        "am_set_flag",
        "expiry_indicator",
        "exercise_style",
        "ss_flag",
        "contract_size",
        "strike_price",
        "strike",
        "best_bid",
        "best_offer",
        "volume",
        "open_interest",
        "last_date",
        "dte",
        "mid",
        "spread",
        "rel_spread",
        "forward_price_om",
        "log_moneyness",
        "impl_volatility",
        "delta",
        "gamma",
        "vega",
        "theta",
        "flag_neg_bid_or_offer",
        "flag_ask_le_bid",
        "flag_zero_bid",
        "flag_missing_iv",
        "flag_neg_volume_or_oi",
        "flag_exdate_before_date",
        "flag_dup_option_date",
        "flag_any_quality_issue",
        "flag_forward_scale_anomaly",
    ]

    pf = pq.ParquetFile(OUT_DIR / "option_prices.parquet")
    research_out = OUT_DIR / "ndx_options_research.parquet"
    daily_out = OUT_DIR / "ndx_daily_features.parquet"
    tmp_out = research_out.with_suffix(".parquet.tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    writer: pq.ParquetWriter | None = None
    prev_day_df: pd.DataFrame | None = None
    prev_date: pd.Timestamp | None = None
    curr_date: pd.Timestamp | None = None
    curr_day_parts: list[pd.DataFrame] = []
    daily_liq_parts: list[pd.DataFrame] = []

    audit = {
        "rows_total": 0,
        "null_spot_close": 0,
        "null_forward_price_om": 0,
        "null_r_interp": 0,
        "null_q": 0,
        "rate_extrapolated_rows": 0,
        "zc_missing_date_ffilled_rows": 0,
        "holiday_shifted_am_rows": 0,
        "forward_scale_anomaly_rows": 0,
        "legacy_symbol_rows": 0,
        "osi_non_ndx_ndxp_rows": 0,
        "osi_root_am_mismatches": 0,
        "non_null_d_iv": 0,
        "non_null_d_delta": 0,
        "non_null_d_mid": 0,
        "row_groups_written": 0,
        "basis_bps_sum": 0.0,
        "basis_bps_abs_sum": 0.0,
        "basis_bps_count": 0,
    }

    try:
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=input_cols).to_pandas()
            df = df.merge(fwd_lookup, on=["date", "exdate", "am_settlement"], how="left")
            df = df.merge(daily_join, on="date", how="left")

            eff_days = df["dte"].astype(np.float64) - np.where(df["am_settlement"] == 1, am_offset_days, 0.0)
            eff_days = np.maximum(eff_days, 1e-4)
            df["eff_days"] = eff_days
            df["t_years"] = eff_days / 365.0
            df["sqrt_t"] = np.sqrt(df["t_years"])

            r_interp = np.full(len(df), np.nan, dtype=np.float64)
            is_extrap = np.zeros(len(df), dtype=bool)
            c_regime = np.empty(len(df), dtype=object)
            c_stale = np.zeros(len(df), dtype=bool)
            c_ffilled = np.zeros(len(df), dtype=bool)
            ed_arr = eff_days.to_numpy()

            for dt, idx in df.groupby("date", sort=False).groups.items():
                pos = df.index.get_indexer(idx)
                d_grid, ldf_grid, reg, stale, ffilled = curves_lookup[dt]
                ed = ed_arr[pos]
                r_interp[pos] = interpolate_zero_rate(d_grid, ldf_grid, ed)
                is_extrap[pos] = (ed < d_grid[0]) | (ed > d_grid[-1])
                c_regime[pos] = reg
                c_stale[pos] = stale
                c_ffilled[pos] = ffilled

            df["r_interp"] = r_interp
            df["discount_factor"] = np.exp(-r_interp * df["t_years"])
            df["curve_regime"] = c_regime
            df["zc_is_stale_repeat"] = c_stale
            df["zc_is_missing_date_ffilled"] = c_ffilled
            df["is_rate_extrapolated"] = is_extrap

            df["f_curve"] = df["spot_close"] * np.exp((df["r_interp"] - df["q"]) * df["t_years"])
            bad_fwd = df["flag_forward_scale_anomaly"].to_numpy()
            df["fwd_basis_pts"] = np.where(~bad_fwd, df["forward_price_om"] - df["f_curve"], np.nan)
            df["fwd_basis_bps"] = np.where(~bad_fwd, 1e4 * df["fwd_basis_pts"] / df["spot_close"], np.nan)
            df["is_holiday_shifted_am"] = (df["am_settlement"] == 1) & (df["exdate"].dt.dayofweek != 4)

            df["forward_moneyness"] = np.where(~bad_fwd, df["strike"] / df["forward_price_om"], np.nan)
            df["spot_moneyness"] = df["strike"] / df["spot_close"]
            df["abs_log_moneyness"] = df["log_moneyness"].abs()
            denom_std = df["impl_volatility"] * df["sqrt_t"]
            df["std_moneyness"] = np.where((denom_std > 0) & (~bad_fwd), df["log_moneyness"] / denom_std, np.nan)
            # Use f_curve for is_otm on the 208 flagged corrupted forward rows; forward_price_om elsewhere
            f_for_otm = np.where(~bad_fwd, df["forward_price_om"], df["f_curve"])
            df["is_otm"] = ((df["cp_flag"] == "C") & (df["strike"] >= f_for_otm)) | (
                (df["cp_flag"] == "P") & (df["strike"] < f_for_otm)
            )

            df["spread_bps_spot"] = 1e4 * df["spread"] / df["spot_close"]
            df["mid_pct_spot"] = df["mid"] / df["spot_close"]
            intrinsic = np.where(
                df["cp_flag"] == "C",
                np.maximum(df["spot_close"] - df["strike"], 0.0),
                np.maximum(df["strike"] - df["spot_close"], 0.0),
            )
            df["intrinsic_value"] = intrinsic
            df["time_value"] = df["mid"] - intrinsic

            df["total_variance"] = (df["impl_volatility"] ** 2) * df["t_years"]
            df["iv_minus_atm30"] = df["impl_volatility"] - df["atm_iv_30d"]
            df["iv_ratio_atm30"] = np.where(df["atm_iv_30d"] > 0, df["impl_volatility"] / df["atm_iv_30d"], np.nan)
            df["iv_minus_rv21"] = df["impl_volatility"] - df["rv_cc_21d"]
            df["iv_var_spread_21"] = (df["impl_volatility"] ** 2) - (df["rv_cc_21d"] ** 2)

            oi = df["open_interest"].astype(np.float64)
            vol = df["volume"].astype(np.float64)
            csize = df["contract_size"].astype(np.float64)
            df["vol_to_oi"] = np.where(oi > 0, vol / oi, np.nan)
            df["dollar_volume"] = vol * df["mid"] * csize
            df["dollar_oi"] = oi * df["mid"] * csize
            df["has_volume"] = df["volume"] > 0
            df["has_oi"] = df["open_interest"] > 0
            df["days_since_last_trade"] = (df["date"] - df["last_date"]).dt.days.astype(np.float64)
            df["log_rel_spread"] = np.where(df["rel_spread"] > -1.0, np.log1p(df["rel_spread"]), np.nan)

            df["dollar_gamma_1pct"] = 0.5 * df["gamma"] * (df["spot_close"] ** 2) * (0.01**2)
            df["vega_per_spread"] = np.where(df["spread"] > 0, df["vega"] / df["spread"], np.nan)

            chg_cols = ("d_iv", "d_delta", "d_gamma", "d_vega", "d_theta", "d_mid")
            for c in chg_cols:
                df[c] = np.nan
            for dt in sorted(df["date"].unique()):
                mask = df["date"] == dt
                day_slice = df.loc[
                    mask,
                    ["optionid", "impl_volatility", "delta", "gamma", "vega", "theta", "mid"],
                ]
                if curr_date is not None and dt != curr_date:
                    prev_day_df = (
                        pd.concat(curr_day_parts, ignore_index=True)
                        if len(curr_day_parts) > 1
                        else curr_day_parts[0]
                    )
                    prev_date = curr_date
                    curr_day_parts = []
                curr_date = dt
                curr_day_parts.append(day_slice)
                is_consec = prev_date is not None and (date_to_idx[dt] - date_to_idx[prev_date] == 1)
                changes = _compute_day_changes(day_slice, prev_day_df, is_consec)
                for c in chg_cols:
                    df.loc[mask, c] = changes[c]

            is_c = (df["cp_flag"] == "C").to_numpy()
            is_am = (df["am_settlement"] == 1).to_numpy()
            is_clean = (~df["flag_any_quality_issue"]).to_numpy()
            vol_i = df["volume"].to_numpy()
            oi_i = df["open_interest"].to_numpy()
            liq_tmp = pd.DataFrame(
                {
                    "date": df["date"].to_numpy(),
                    "n_contracts": 1,
                    "n_valid_clean": is_clean.astype(np.int64),
                    "total_volume": vol_i,
                    "total_oi": oi_i,
                    "call_volume": np.where(is_c, vol_i, 0),
                    "put_volume": np.where(~is_c, vol_i, 0),
                    "call_oi": np.where(is_c, oi_i, 0),
                    "put_oi": np.where(~is_c, oi_i, 0),
                    "am_volume": np.where(is_am, vol_i, 0),
                    "pm_volume": np.where(~is_am, vol_i, 0),
                    "total_dollar_volume": df["dollar_volume"].to_numpy(),
                    "rel_spread_clean": np.where(is_clean, df["rel_spread"].to_numpy(), np.nan),
                }
            )
            liq_grp = (
                liq_tmp.groupby("date", sort=True)
                .agg(
                    n_contracts=("n_contracts", "sum"),
                    n_valid_clean=("n_valid_clean", "sum"),
                    total_volume=("total_volume", "sum"),
                    total_oi=("total_oi", "sum"),
                    call_volume=("call_volume", "sum"),
                    put_volume=("put_volume", "sum"),
                    call_oi=("call_oi", "sum"),
                    put_oi=("put_oi", "sum"),
                    am_volume=("am_volume", "sum"),
                    pm_volume=("pm_volume", "sum"),
                    total_dollar_volume=("total_dollar_volume", "sum"),
                    median_rel_spread_clean=("rel_spread_clean", "median"),
                )
                .reset_index()
            )
            daily_liq_parts.append(liq_grp)

            audit["rows_total"] += len(df)
            audit["null_spot_close"] += int(df["spot_close"].isna().sum())
            audit["null_forward_price_om"] += int(df["forward_price_om"].isna().sum())
            audit["null_r_interp"] += int(df["r_interp"].isna().sum())
            audit["null_q"] += int(df["q"].isna().sum())
            audit["rate_extrapolated_rows"] += int(df["is_rate_extrapolated"].sum())
            audit["zc_missing_date_ffilled_rows"] += int(df["zc_is_missing_date_ffilled"].sum())
            audit["holiday_shifted_am_rows"] += int(df["is_holiday_shifted_am"].sum())
            audit["forward_scale_anomaly_rows"] += int(bad_fwd.sum())
            audit["legacy_symbol_rows"] += int((df["symbol_flag"] == 0).sum())
            is_osi = df["symbol_flag"] == 1
            audit["osi_non_ndx_ndxp_rows"] += int((is_osi & ~df["root"].isin(["NDX", "NDXP"])).sum())
            audit["osi_root_am_mismatches"] += int(
                (
                    is_osi
                    & (
                        ((df["root"] == "NDX") & (df["am_settlement"] != 1))
                        | ((df["root"] == "NDXP") & (df["am_settlement"] != 0))
                    )
                ).sum()
            )
            audit["non_null_d_iv"] += int(df["d_iv"].notna().sum())
            audit["non_null_d_delta"] += int(df["d_delta"].notna().sum())
            audit["non_null_d_mid"] += int(df["d_mid"].notna().sum())
            b = df["fwd_basis_bps"].dropna()
            audit["basis_bps_sum"] += float(b.sum())
            audit["basis_bps_abs_sum"] += float(b.abs().sum())
            audit["basis_bps_count"] += int(len(b))

            table = pa.Table.from_pandas(df[RESEARCH_COLS], schema=RESEARCH_SCHEMA, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_out, RESEARCH_SCHEMA, compression="snappy")
            writer.write_table(table)
            audit["row_groups_written"] += 1
            print(f"[integrate] rg {rg+1}/{pf.num_row_groups}: {audit['rows_total']:,} rows written", flush=True)
    finally:
        if writer is not None:
            writer.close()

    if research_out.exists():
        research_out.unlink()
    tmp_out.replace(research_out)

    liq_all = (
        pd.concat(daily_liq_parts, ignore_index=True)
        .groupby("date", sort=True)
        .agg(
            n_contracts=("n_contracts", "sum"),
            n_valid_clean=("n_valid_clean", "sum"),
            total_volume=("total_volume", "sum"),
            total_oi=("total_oi", "sum"),
            call_volume=("call_volume", "sum"),
            put_volume=("put_volume", "sum"),
            call_oi=("call_oi", "sum"),
            put_oi=("put_oi", "sum"),
            am_volume=("am_volume", "sum"),
            pm_volume=("pm_volume", "sum"),
            total_dollar_volume=("total_dollar_volume", "sum"),
            median_rel_spread_clean=("median_rel_spread_clean", "median"),
        )
        .reset_index()
    )
    liq_all["put_call_vol_ratio"] = np.where(
        liq_all["call_volume"] > 0, liq_all["put_volume"] / liq_all["call_volume"], np.nan
    )
    liq_all["put_call_oi_ratio"] = np.where(
        liq_all["call_oi"] > 0, liq_all["put_oi"] / liq_all["call_oi"], np.nan
    )
    liq_all["pm_volume_share"] = np.where(
        liq_all["total_volume"] > 0, liq_all["pm_volume"] / liq_all["total_volume"], np.nan
    )
    daily_full = daily.merge(liq_all, on="date", how="left")
    daily_full.to_parquet(daily_out, index=False, compression="snappy")

    research_size_mb = research_out.stat().st_size / (1024**2)
    daily_size_kb = daily_out.stat().st_size / 1024.0
    mean_basis_bps = audit["basis_bps_sum"] / max(audit["basis_bps_count"], 1)
    mae_basis_bps = audit["basis_bps_abs_sum"] / max(audit["basis_bps_count"], 1)

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "outputs": {
            "ndx_options_research": {
                "path": str(research_out),
                "rows": audit["rows_total"],
                "cols": len(RESEARCH_COLS),
                "size_mb": round(research_size_mb, 2),
            },
            "ndx_daily_features": {
                "path": str(daily_out),
                "rows": int(len(daily_full)),
                "cols": int(daily_full.shape[1]),
                "size_kb": round(daily_size_kb, 1),
            },
        },
        "integration_checks": {
            "null_spot_close": audit["null_spot_close"],
            "null_forward_price_om": audit["null_forward_price_om"],
            "null_r_interp": audit["null_r_interp"],
            "null_q": audit["null_q"],
            "zc_missing_dates_ffilled": missing_zc_dates,
            "zc_missing_date_ffilled_rows": audit["zc_missing_date_ffilled_rows"],
            "forward_scale_anomaly_rows": audit["forward_scale_anomaly_rows"],
            "legacy_symbol_rows": audit["legacy_symbol_rows"],
            "osi_non_ndx_ndxp_rows": audit["osi_non_ndx_ndxp_rows"],
            "osi_root_am_mismatches": audit["osi_root_am_mismatches"],
            "rate_extrapolated_rows": audit["rate_extrapolated_rows"],
            "rate_extrapolated_pct": round(100.0 * audit["rate_extrapolated_rows"] / audit["rows_total"], 3),
            "holiday_shifted_am_rows": audit["holiday_shifted_am_rows"],
            "forward_basis_mean_bps": round(mean_basis_bps, 3),
            "forward_basis_mae_bps": round(mae_basis_bps, 3),
        },
        "feature_coverage": {
            "non_null_d_iv": audit["non_null_d_iv"],
            "non_null_d_delta": audit["non_null_d_delta"],
            "non_null_d_mid": audit["non_null_d_mid"],
            "rv_yz_21d_non_null_days": int(daily_full["rv_yz_21d"].notna().sum()),
            "rv_cc_21d_non_null_days": int(daily_full["rv_cc_21d"].notna().sum()),
            "vol_regime_trailing_days": {
                str(k): int(v) for k, v in daily_full["vol_regime_trailing"].value_counts().items()
            },
            "vol_regime_static_days": {
                str(k): int(v) for k, v in daily_full["vol_regime_static"].value_counts().items()
            },
        },
    }
    audit_path = TABLES_DIR / "phase5_6_audit_2005_2024.json"
    audit_path.write_text(json.dumps(report, indent=2))
    print(f"[saved] {daily_out} ({daily_size_kb:.1f} KB, {len(daily_full)} rows)", flush=True)
    print(f"[saved] {research_out} ({research_size_mb:.1f} MB, {audit['rows_total']:,} rows)", flush=True)
    print(f"[saved] {audit_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleaned and integrated 2005-2024 NDX Parquet datasets.")
    parser.add_argument(
        "--stage",
        choices=("small", "options", "cleaned", "integrated", "all"),
        default="all",
    )
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    if args.stage in ("small", "cleaned", "all"):
        clean_small_tables()
    if args.stage in ("options", "cleaned", "all"):
        build_option_prices_parquet(chunksize=args.chunksize)
    if args.stage in ("integrated", "all"):
        build_integrated_dataset()


if __name__ == "__main__":
    main()
