"""Phase 5 (Data Integration) + Phase 6 (Feature Engineering) unified pipeline.

Reads the 7 validated Parquet tables from data/processed/ (without modifying them)
and produces two research-ready outputs with ZERO dropped rows:
  1. data/processed/ndx_daily_features.parquet   (1,258 daily rows — curves, RV, IV, regimes, liquidity)
  2. data/processed/ndx_options_research.parquet (20,679,242 option rows — fully integrated & engineered)

Also writes a full Phase 5 & 6 audit report to results/tables/phase5_6_audit.json.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.calculations import interpolate_zero_rate
from src.data_loading import DATA_PROCESSED, PROCESSED_FILES, RESULTS_TABLES, load_processed
from src.features import build_daily_features

DAILY_OUT = DATA_PROCESSED / "ndx_daily_features.parquet"
RESEARCH_OUT = DATA_PROCESSED / "ndx_options_research.parquet"

RESEARCH_SCHEMA = pa.schema(
    [
        # Phase 5 keys & original contract/quote identifiers (all preserved)
        ("secid", pa.int32()),
        ("date", pa.timestamp("ns")),
        ("exdate", pa.timestamp("ns")),
        ("optionid", pa.int64()),
        ("symbol", pa.string()),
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
        # Phase 5 integrated market context (spot, forward, zero curve, dividend yield)
        ("spot_close", pa.float64()),
        ("spot_log_return", pa.float64()),
        ("forward_price_om", pa.float64()),
        ("has_both_am_pm", pa.bool_()),
        ("r_interp", pa.float64()),
        ("discount_factor", pa.float64()),
        ("q", pa.float64()),
        ("div_is_zero_clamped", pa.bool_()),
        ("curve_regime", pa.string()),
        ("zc_is_stale_repeat", pa.bool_()),
        ("is_rate_extrapolated", pa.bool_()),
        ("f_curve", pa.float64()),
        ("fwd_basis_pts", pa.float64()),
        ("fwd_basis_bps", pa.float64()),
        ("is_holiday_shifted_am", pa.bool_()),
        # Phase 6: Time to expiration & moneyness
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
        # Phase 6: Option prices & bid-ask spreads
        ("mid", pa.float64()),
        ("spread", pa.float64()),
        ("rel_spread", pa.float64()),
        ("spread_bps_spot", pa.float64()),
        ("mid_pct_spot", pa.float64()),
        ("intrinsic_value", pa.float64()),
        ("time_value", pa.float64()),
        # Phase 6: Implied, realized & historical volatility + regimes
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
        # Phase 6: Liquidity measures
        ("vol_to_oi", pa.float64()),
        ("dollar_volume", pa.float64()),
        ("dollar_oi", pa.float64()),
        ("has_volume", pa.bool_()),
        ("has_oi", pa.bool_()),
        ("days_since_last_trade", pa.float64()),
        ("log_rel_spread", pa.float64()),
        # Phase 6: Greeks & exact 1-trading-day changes (same optionid)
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
        # Non-destructive quality flags (all preserved from Phase 4)
        ("flag_neg_bid_or_offer", pa.bool_()),
        ("flag_ask_le_bid", pa.bool_()),
        ("flag_zero_bid", pa.bool_()),
        ("flag_missing_iv", pa.bool_()),
        ("flag_neg_volume_or_oi", pa.bool_()),
        ("flag_exdate_before_date", pa.bool_()),
        ("flag_dup_option_date", pa.bool_()),
        ("flag_any_quality_issue", pa.bool_()),
    ]
)

ORDERED_COLS = [f.name for f in RESEARCH_SCHEMA]

INPUT_COLS = [
    "secid",
    "date",
    "exdate",
    "optionid",
    "symbol",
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
]


def _compute_day_changes(
    day_df: pd.DataFrame,
    prev_day_df: pd.DataFrame | None,
    is_consecutive: bool,
) -> dict[str, np.ndarray]:
    """Compute exact 1-trading-day changes in IV, Greeks, and mid for matching optionids."""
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


def run_phase5_6_pipeline(am_offset_days: float = 0.5) -> dict[str, Any]:
    """Execute Phase 5 integration and Phase 6 feature engineering across all 20.7M rows."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

    print("[load] reading reference Parquet tables...", flush=True)
    spot = load_processed("spot_daily")
    dy = load_processed("dividend_yield")
    zc = load_processed("zero_curve")
    fwd = load_processed("forward_curve")
    vs = load_processed("vol_surface_std")

    # Build Phase 6 daily feature table first
    daily = build_daily_features(spot, dy, zc, vs)
    trading_dates = sorted(daily["date"].unique())
    date_to_idx = {dt: i for i, dt in enumerate(trading_dates)}

    # Lookup structures for ultra-fast row-group integration
    curves = {
        dt: (
            g["days"].to_numpy(dtype=float),
            g["log_df"].to_numpy(dtype=float),
            g["curve_regime"].iloc[0],
            bool(g["is_stale_repeat"].iloc[0]),
        )
        for dt, g in zc.sort_values(["date", "days"]).groupby("date", sort=True)
    }
    fwd_lookup = fwd[["date", "exdate", "am_settlement", "has_both_am_pm"]]
    daily_join_cols = [
        "date",
        "close",
        "log_return",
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
    daily_join = daily[daily_join_cols].rename(
        columns={"close": "spot_close", "log_return": "spot_log_return"}
    )

    pf = pq.ParquetFile(PROCESSED_FILES["option_prices"])
    tmp_out = RESEARCH_OUT.with_suffix(".parquet.tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    writer: pq.ParquetWriter | None = None
    prev_day_df: pd.DataFrame | None = None
    prev_date: pd.Timestamp | None = None
    curr_date: pd.Timestamp | None = None
    curr_day_parts: list[pd.DataFrame] = []

    # Accumulators for daily liquidity table & audit
    daily_liq_parts: list[pd.DataFrame] = []
    audit = {
        "rows_total": 0,
        "null_spot_close": 0,
        "null_forward_price_om": 0,
        "null_r_interp": 0,
        "null_q": 0,
        "rate_extrapolated_rows": 0,
        "holiday_shifted_am_rows": 0,
        "root_am_mismatches": 0,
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
            df = pf.read_row_group(rg, columns=INPUT_COLS).to_pandas()

            # Join forward metadata (exact 3-col key) + daily market/vol/regime features
            df = df.merge(fwd_lookup, on=["date", "exdate", "am_settlement"], how="left")
            df = df.merge(daily_join, on="date", how="left")

            # Settlement-adjusted time to expiration
            eff_days = df["dte"].astype(np.float64) - np.where(
                df["am_settlement"] == 1, am_offset_days, 0.0
            )
            eff_days = np.maximum(eff_days, 1e-4)
            df["eff_days"] = eff_days
            df["t_years"] = eff_days / 365.0
            df["sqrt_t"] = np.sqrt(df["t_years"])

            # Interpolate zero rates in log-DF space per date
            r_interp = np.full(len(df), np.nan, dtype=np.float64)
            is_extrap = np.zeros(len(df), dtype=bool)
            c_regime = np.empty(len(df), dtype=object)
            c_stale = np.zeros(len(df), dtype=bool)

            for dt, idx in df.groupby("date", sort=False).groups.items():
                pos = df.index.get_indexer(idx)
                d_grid, ldf_grid, reg, stale = curves[dt]
                ed = eff_days.to_numpy()[pos]
                r_interp[pos] = interpolate_zero_rate(d_grid, ldf_grid, ed)
                is_extrap[pos] = (ed < d_grid[0]) | (ed > d_grid[-1])
                c_regime[pos] = reg
                c_stale[pos] = stale

            df["r_interp"] = r_interp
            df["discount_factor"] = np.exp(-r_interp * df["t_years"])
            df["curve_regime"] = c_regime
            df["zc_is_stale_repeat"] = c_stale
            df["is_rate_extrapolated"] = is_extrap

            # Forward reconciliation (OptionMetrics vs curve formula)
            df["f_curve"] = df["spot_close"] * np.exp((df["r_interp"] - df["q"]) * df["t_years"])
            df["fwd_basis_pts"] = df["forward_price_om"] - df["f_curve"]
            df["fwd_basis_bps"] = 1e4 * df["fwd_basis_pts"] / df["spot_close"]

            # Holiday-shifted AM expiry check (Thursday instead of Friday)
            df["is_holiday_shifted_am"] = (df["am_settlement"] == 1) & (df["exdate"].dt.dayofweek != 4)

            # Moneyness features
            df["forward_moneyness"] = df["strike"] / df["forward_price_om"]
            df["spot_moneyness"] = df["strike"] / df["spot_close"]
            df["abs_log_moneyness"] = df["log_moneyness"].abs()
            denom_std = df["impl_volatility"] * df["sqrt_t"]
            df["std_moneyness"] = np.where(denom_std > 0, df["log_moneyness"] / denom_std, np.nan)
            df["is_otm"] = ((df["cp_flag"] == "C") & (df["strike"] >= df["forward_price_om"])) | (
                (df["cp_flag"] == "P") & (df["strike"] < df["forward_price_om"])
            )

            # Price, spread, intrinsic & time value features
            df["spread_bps_spot"] = 1e4 * df["spread"] / df["spot_close"]
            df["mid_pct_spot"] = df["mid"] / df["spot_close"]
            intrinsic = np.where(
                df["cp_flag"] == "C",
                np.maximum(df["spot_close"] - df["strike"], 0.0),
                np.maximum(df["strike"] - df["spot_close"], 0.0),
            )
            df["intrinsic_value"] = intrinsic
            df["time_value"] = df["mid"] - intrinsic

            # Implied & realized volatility features
            df["total_variance"] = (df["impl_volatility"] ** 2) * df["t_years"]
            df["iv_minus_atm30"] = df["impl_volatility"] - df["atm_iv_30d"]
            df["iv_ratio_atm30"] = np.where(
                df["atm_iv_30d"] > 0, df["impl_volatility"] / df["atm_iv_30d"], np.nan
            )
            df["iv_minus_rv21"] = df["impl_volatility"] - df["rv_cc_21d"]
            df["iv_var_spread_21"] = (df["impl_volatility"] ** 2) - (df["rv_cc_21d"] ** 2)

            # Liquidity features
            oi = df["open_interest"].astype(np.float64)
            vol = df["volume"].astype(np.float64)
            csize = df["contract_size"].astype(np.float64)
            df["vol_to_oi"] = np.where(oi > 0, vol / oi, np.nan)
            df["dollar_volume"] = vol * df["mid"] * csize
            df["dollar_oi"] = oi * df["mid"] * csize
            df["has_volume"] = df["volume"] > 0
            df["has_oi"] = df["open_interest"] > 0
            df["days_since_last_trade"] = (df["date"] - df["last_date"]).dt.days.astype(np.float64)
            df["log_rel_spread"] = np.where(
                df["rel_spread"] > -1.0, np.log1p(df["rel_spread"]), np.nan
            )

            # Greek-derived features
            df["dollar_gamma_1pct"] = 0.5 * df["gamma"] * (df["spot_close"] ** 2) * (0.01 ** 2)
            df["vega_per_spread"] = np.where(df["spread"] > 0, df["vega"] / df["spread"], np.nan)

            # Exact 1-trading-day changes (same optionid on immediately preceding trading day)
            # Row groups are date-ordered; iterate per distinct date inside the row group.
            chg_cols = ("d_iv", "d_delta", "d_gamma", "d_vega", "d_theta", "d_mid")
            for c in chg_cols:
                df[c] = np.nan

            for dt in sorted(df["date"].unique()):
                mask = df["date"] == dt
                day_slice = df.loc[
                    mask,
                    ["optionid", "impl_volatility", "delta", "gamma", "vega", "theta", "mid"],
                ]
                # Advance rolling state only when moving to a strictly new trading date
                # so dates split across row-group boundaries compute exact 1-day changes.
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

                is_consec = (
                    prev_date is not None
                    and (date_to_idx[dt] - date_to_idx[prev_date] == 1)
                )
                changes = _compute_day_changes(day_slice, prev_day_df, is_consec)
                for c in chg_cols:
                    df.loc[mask, c] = changes[c]

            # Vectorized daily liquidity & positioning aggregate
            is_c = (df["cp_flag"] == "C").to_numpy()
            is_p = ~is_c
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
                    "put_volume": np.where(is_p, vol_i, 0),
                    "call_oi": np.where(is_c, oi_i, 0),
                    "put_oi": np.where(is_p, oi_i, 0),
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

            # Audit counters
            audit["rows_total"] += len(df)
            audit["null_spot_close"] += int(df["spot_close"].isna().sum())
            audit["null_forward_price_om"] += int(df["forward_price_om"].isna().sum())
            audit["null_r_interp"] += int(df["r_interp"].isna().sum())
            audit["null_q"] += int(df["q"].isna().sum())
            audit["rate_extrapolated_rows"] += int(df["is_rate_extrapolated"].sum())
            audit["holiday_shifted_am_rows"] += int(df["is_holiday_shifted_am"].sum())
            audit["root_am_mismatches"] += int(
                (
                    ((df["root"] == "NDX") & (df["am_settlement"] != 1))
                    | ((df["root"] == "NDXP") & (df["am_settlement"] != 0))
                ).sum()
            )
            audit["non_null_d_iv"] += int(df["d_iv"].notna().sum())
            audit["non_null_d_delta"] += int(df["d_delta"].notna().sum())
            audit["non_null_d_mid"] += int(df["d_mid"].notna().sum())
            b = df["fwd_basis_bps"].dropna()
            audit["basis_bps_sum"] += float(b.sum())
            audit["basis_bps_abs_sum"] += float(b.abs().sum())
            audit["basis_bps_count"] += int(len(b))

            table = pa.Table.from_pandas(
                df[ORDERED_COLS],
                schema=RESEARCH_SCHEMA,
                preserve_index=False,
            )
            if writer is None:
                writer = pq.ParquetWriter(tmp_out, RESEARCH_SCHEMA, compression="snappy")
            writer.write_table(table)
            audit["row_groups_written"] += 1
            print(
                f"[integrate] rg {rg+1}/{pf.num_row_groups}: {audit['rows_total']:,} rows written",
                flush=True,
            )
    finally:
        if writer is not None:
            writer.close()

    if RESEARCH_OUT.exists():
        RESEARCH_OUT.unlink()
    tmp_out.replace(RESEARCH_OUT)

    # Combine daily liquidity aggregates across row-group boundaries (a date can split across 2 row groups)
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
    daily_full.to_parquet(DAILY_OUT, index=False, compression="snappy")

    research_size_mb = RESEARCH_OUT.stat().st_size / (1024**2)
    daily_size_kb = DAILY_OUT.stat().st_size / 1024
    mean_basis_bps = audit["basis_bps_sum"] / max(audit["basis_bps_count"], 1)
    mae_basis_bps = audit["basis_bps_abs_sum"] / max(audit["basis_bps_count"], 1)

    report = {
        "outputs": {
            "ndx_options_research": {
                "path": str(RESEARCH_OUT),
                "rows": audit["rows_total"],
                "cols": len(ORDERED_COLS),
                "size_mb": round(research_size_mb, 2),
            },
            "ndx_daily_features": {
                "path": str(DAILY_OUT),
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
            "root_am_mismatches": audit["root_am_mismatches"],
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
            "vol_regime_trailing_days": {
                str(k): int(v) for k, v in daily_full["vol_regime_trailing"].value_counts().items()
            },
            "vol_regime_static_days": {
                str(k): int(v) for k, v in daily_full["vol_regime_static"].value_counts().items()
            },
        },
    }
    audit_path = RESULTS_TABLES / "phase5_6_audit.json"
    audit_path.write_text(json.dumps(report, indent=2))
    print(f"[saved] {DAILY_OUT} ({daily_size_kb:.1f} KB, {len(daily_full)} rows)", flush=True)
    print(f"[saved] {RESEARCH_OUT} ({research_size_mb:.1f} MB, {audit['rows_total']:,} rows)", flush=True)
    print(f"[saved] {audit_path}", flush=True)
    return report


def main() -> None:
    run_phase5_6_pipeline()


if __name__ == "__main__":
    main()
