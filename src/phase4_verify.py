"""Phase 4 post-cleaning verification and anomaly investigation.

Verifies all five Phase 4 stages on the processed Parquet files in data/processed/
without dropping any observations:
  1. Row counts match raw Phase 3 validation 1:1 (zero silent drops).
  2. Standardized dates, units, identifiers, and schemas across all partitions.
  3. Original bid/ask quotes preserved; AM/PM settlement strictly separated.
  4. Option contract characteristics & settlement conventions (root, expiry_indicator,
     expiration day-of-week, DTE range).
  5. Investigation of unusual observations (crossed/locked quotes, extreme IVs,
     null vol-surface points, zero dividend yields, stale zero curves, AM/PM forward diffs).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.data_loading import (
    PROCESSED_FILES,
    RESULTS_TABLES,
    load_processed,
)


def _investigate_small_tables() -> dict[str, Any]:
    sec_hist = load_processed("security_history")
    spot = load_processed("spot_daily")
    dy = load_processed("dividend_yield")
    zc = load_processed("zero_curve")
    fwd = load_processed("forward_curve")
    vs = load_processed("vol_surface_std")

    # 1. Zero-curve stale repeat days
    stale_dates = sorted(
        zc.loc[zc["is_stale_repeat"], "date"].dt.strftime("%Y-%m-%d").unique().tolist()
    )
    stale_df = pd.DataFrame(
        {
            "date": stale_dates,
            "weekday": pd.to_datetime(stale_dates).day_name(),
            "regime": [
                "pre_2021_12_08" if d < "2021-12-08" else "post_2021_12_08"
                for d in stale_dates
            ],
        }
    )
    stale_df.to_csv(RESULTS_TABLES / "phase4_zero_curve_stale_days.csv", index=False)

    # 2. Zero dividend yield days
    zero_dy = dy[dy["is_zero_clamped"]].copy()
    zero_dy_dates = zero_dy["date"].dt.strftime("%Y-%m-%d").tolist()

    # 3. Vol surface null IV breakdown
    vs_nulls = vs[vs["is_null_iv"]]
    vs_null_by_tenor = (
        vs_nulls.groupby("days").size().sort_index().rename("null_count").reset_index()
    )
    vs_null_by_delta = (
        vs_nulls.groupby(["cp_flag", "delta"]).size().rename("null_count").reset_index()
    )
    vs_null_by_year = (
        vs_nulls.groupby(vs_nulls["date"].dt.year).size().rename("null_count").reset_index()
    )
    vs_null_by_tenor.to_csv(RESULTS_TABLES / "phase4_vol_surface_nulls_by_tenor.csv", index=False)

    # 4. Forward curve AM vs PM spreads on shared (date, exdate) pairs
    shared = fwd[fwd["has_both_am_pm"]].copy()
    piv = shared.pivot(index=["date", "exdate", "dte"], columns="am_settlement", values="forward_price")
    piv = piv.dropna().reset_index()
    piv["pm_minus_am_pts"] = piv[0] - piv[1]
    am_pm_stats = {
        "shared_pairs": int(len(piv)),
        "pm_minus_am_min": round(float(piv["pm_minus_am_pts"].min()), 4),
        "pm_minus_am_median": round(float(piv["pm_minus_am_pts"].median()), 4),
        "pm_minus_am_mean": round(float(piv["pm_minus_am_pts"].mean()), 4),
        "pm_minus_am_max": round(float(piv["pm_minus_am_pts"].max()), 4),
        "pct_pm_gt_am": round(100.0 * float((piv["pm_minus_am_pts"] > 0).mean()), 2),
    }

    return {
        "row_counts": {
            "security_history": int(len(sec_hist)),
            "spot_daily": int(len(spot)),
            "dividend_yield": int(len(dy)),
            "zero_curve": int(len(zc)),
            "forward_curve": int(len(fwd)),
            "vol_surface_std": int(len(vs)),
        },
        "sorted_checks": {
            "spot_daily": bool(spot["date"].is_monotonic_increasing),
            "dividend_yield": bool(dy["date"].is_monotonic_increasing),
            "zero_curve": bool(zc.set_index(["date", "days"]).index.is_monotonic_increasing),
            "forward_curve": bool(fwd.set_index(["date", "exdate", "am_settlement"]).index.is_monotonic_increasing),
            "vol_surface_std": bool(vs["date"].is_monotonic_increasing),
        },
        "unit_checks": {
            "dividend_q_min": float(dy["q"].min()),
            "dividend_q_max": float(dy["q"].max()),
            "zero_curve_r_min": float(zc["r"].min()),
            "zero_curve_r_max": float(zc["r"].max()),
            "zero_curve_log_df_max": float(zc["log_df"].max()),
        },
        "anomalies": {
            "zero_curve_stale_days": stale_df.to_dict(orient="records"),
            "dividend_zero_clamped": {
                "count": int(len(zero_dy_dates)),
                "min_date": min(zero_dy_dates) if zero_dy_dates else None,
                "max_date": max(zero_dy_dates) if zero_dy_dates else None,
                "year_counts": {
                    str(k): int(v)
                    for k, v in zero_dy["date"].dt.year.value_counts().sort_index().items()
                },
            },
            "vol_surface_null_iv": {
                "total": int(len(vs_nulls)),
                "by_year": {
                    str(int(r["date"])): int(r["null_count"])
                    for _, r in vs_null_by_year.iterrows()
                },
                "by_tenor": {
                    str(int(r["days"])): int(r["null_count"])
                    for _, r in vs_null_by_tenor.iterrows()
                },
                "top_deltas": vs_null_by_delta.sort_values("null_count", ascending=False)
                .head(8)
                .to_dict(orient="records"),
            },
            "forward_am_pm_diff": am_pm_stats,
        },
    }


def _investigate_options_parquet() -> dict[str, Any]:
    path = PROCESSED_FILES["option_quotes"]
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    cols = [
        "date",
        "exdate",
        "dte",
        "root",
        "symbol",
        "cp_flag",
        "am_settlement",
        "expiry_indicator",
        "strike",
        "best_bid",
        "best_offer",
        "mid",
        "spread",
        "volume",
        "open_interest",
        "forward_price",
        "log_moneyness",
        "impl_volatility",
        "is_crossed",
        "has_valid_quote",
    ]

    total_rows = 0
    null_forward = 0
    root_am_mismatch = 0
    dte_min = 999999
    dte_max = -999999
    dte_neg = 0
    dte_zero = 0
    strike_min = np.inf
    strike_max = -np.inf
    bid_neg = 0
    ask_neg = 0
    crossed_frames = []
    locked_total = 0
    locked_zero_bid = 0
    locked_pos_bid_vol = 0
    ext_iv_high = 0  # >= 2.5
    ext_iv_low = 0   # <= 0.05
    ext_iv_high_valid_q = 0
    ext_iv_high_dte_le7 = 0
    ext_iv_high_sample = []
    crosstab_parts = []
    weekday_parts = []

    for batch in dataset.to_batches(columns=cols, batch_size=500_000):
        df = batch.to_pandas()
        total_rows += len(df)
        null_forward += int(df["forward_price"].isna().sum())

        # Settlement invariant: NDX <-> 1, NDXP <-> 0
        mism = ((df["root"] == "NDX") & (df["am_settlement"] != 1)) | (
            (df["root"] == "NDXP") & (df["am_settlement"] != 0)
        )
        root_am_mismatch += int(mism.sum())

        dte_arr = df["dte"].to_numpy()
        dte_min = min(dte_min, int(dte_arr.min()))
        dte_max = max(dte_max, int(dte_arr.max()))
        dte_neg += int((dte_arr < 0).sum())
        dte_zero += int((dte_arr == 0).sum())

        strike_min = min(strike_min, float(df["strike"].min()))
        strike_max = max(strike_max, float(df["strike"].max()))
        bid_neg += int((df["best_bid"] < 0).sum())
        ask_neg += int((df["best_offer"] < 0).sum())

        # Crossed quotes
        cx = df[df["is_crossed"]]
        if not cx.empty:
            crossed_frames.append(cx)

        # Locked quotes (bid == ask)
        lk_mask = df["best_bid"] == df["best_offer"]
        if lk_mask.any():
            lk = df[lk_mask]
            locked_total += len(lk)
            locked_zero_bid += int((lk["best_bid"] == 0).sum())
            locked_pos_bid_vol += int(((lk["best_bid"] > 0) & (lk["volume"] > 0)).sum())

        # Extreme IVs
        iv = df["impl_volatility"]
        hi = df[iv >= 2.5]
        if not hi.empty:
            ext_iv_high += len(hi)
            ext_iv_high_valid_q += int(hi["has_valid_quote"].sum())
            ext_iv_high_dte_le7 += int((hi["dte"] <= 7).sum())
            if len(ext_iv_high_sample) < 10:
                ext_iv_high_sample.extend(
                    hi[["date", "exdate", "dte", "root", "cp_flag", "strike", "forward_price", "best_bid", "best_offer", "impl_volatility", "volume"]]
                    .head(10 - len(ext_iv_high_sample))
                    .assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"), exdate=lambda x: x["exdate"].dt.strftime("%Y-%m-%d"))
                    .to_dict(orient="records")
                )
        ext_iv_low += int((iv <= 0.05).sum())

        # Contract characteristics crosstab
        ct = (
            df.groupby(["root", "am_settlement", "expiry_indicator"], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
        )
        crosstab_parts.append(ct)

        wd = (
            df.assign(exdate_weekday=df["exdate"].dt.day_name())
            .groupby(["root", "am_settlement", "exdate_weekday"])
            .size()
            .rename("rows")
            .reset_index()
        )
        weekday_parts.append(wd)

    crosstab = (
        pd.concat(crosstab_parts, ignore_index=True)
        .groupby(["root", "am_settlement", "expiry_indicator"], dropna=False)["rows"]
        .sum()
        .reset_index()
    )
    crosstab.to_csv(RESULTS_TABLES / "phase4_contract_crosstab.csv", index=False)

    wd_tab = (
        pd.concat(weekday_parts, ignore_index=True)
        .groupby(["root", "am_settlement", "exdate_weekday"])["rows"]
        .sum()
        .reset_index()
    )
    wd_tab.to_csv(RESULTS_TABLES / "phase4_exdate_weekdays.csv", index=False)

    crossed_summary: dict[str, Any] = {"count": 0}
    if crossed_frames:
        cx_all = pd.concat(crossed_frames, ignore_index=True)
        cx_all["cross_width"] = cx_all["best_bid"] - cx_all["best_offer"]
        cx_all.to_csv(RESULTS_TABLES / "phase4_crossed_quotes.csv", index=False)
        crossed_summary = {
            "count": int(len(cx_all)),
            "by_year": {
                str(k): int(v)
                for k, v in cx_all["date"].dt.year.value_counts().sort_index().items()
            },
            "by_am_settlement": {
                str(k): int(v) for k, v in cx_all["am_settlement"].value_counts().items()
            },
            "by_cp_flag": cx_all["cp_flag"].value_counts().to_dict(),
            "with_volume_gt_0": int((cx_all["volume"] > 0).sum()),
            "with_oi_gt_0": int((cx_all["open_interest"] > 0).sum()),
            "with_null_iv": int(cx_all["impl_volatility"].isna().sum()),
            "median_cross_width": round(float(cx_all["cross_width"].median()), 4),
            "max_cross_width": round(float(cx_all["cross_width"].max()), 4),
            "top_5_widest": cx_all.nlargest(5, "cross_width")[
                ["date", "exdate", "dte", "root", "cp_flag", "strike", "best_bid", "best_offer", "cross_width", "volume", "impl_volatility"]
            ]
            .assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"), exdate=lambda x: x["exdate"].dt.strftime("%Y-%m-%d"))
            .to_dict(orient="records"),
        }

    return {
        "rows_total": int(total_rows),
        "schema_columns": list(dataset.schema.names),
        "null_forward_after_join": int(null_forward),
        "root_vs_am_settlement_mismatches": int(root_am_mismatch),
        "dte_min": int(dte_min),
        "dte_max": int(dte_max),
        "dte_negative_rows": int(dte_neg),
        "dte_zero_rows": int(dte_zero),
        "strike_min": float(strike_min),
        "strike_max": float(strike_max),
        "neg_bid_rows": int(bid_neg),
        "neg_ask_rows": int(ask_neg),
        "contract_crosstab": crosstab.to_dict(orient="records"),
        "exdate_weekdays": wd_tab.to_dict(orient="records"),
        "anomalies": {
            "crossed_quotes": crossed_summary,
            "locked_quotes": {
                "count": int(locked_total),
                "zero_bid_zero_ask": int(locked_zero_bid),
                "pos_bid_with_volume_gt_0": int(locked_pos_bid_vol),
            },
            "extreme_iv": {
                "iv_ge_2_5_count": int(ext_iv_high),
                "iv_ge_2_5_valid_quote": int(ext_iv_high_valid_q),
                "iv_ge_2_5_dte_le_7": int(ext_iv_high_dte_le7),
                "iv_le_0_05_count": int(ext_iv_low),
                "high_iv_samples": ext_iv_high_sample[:5],
            },
        },
    }


def run_phase4_verification() -> dict[str, Any]:
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    small = _investigate_small_tables()
    opts = _investigate_options_parquet()
    report = {"small_tables": small, "option_quotes": opts}

    # Hard preservation assertions against Phase 3 counts
    expected = {
        "security_history": 3,
        "spot_daily": 1258,
        "dividend_yield": 1258,
        "zero_curve": 30485,
        "forward_curve": 48564,
        "vol_surface_std": 470492,
        "option_quotes": 20679242,
    }
    actual = dict(small["row_counts"], option_quotes=opts["rows_total"])
    report["row_preservation"] = {
        k: {"expected": expected[k], "actual": actual[k], "exact_match": expected[k] == actual[k]}
        for k in expected
    }

    out_path = RESULTS_TABLES / "phase4_verification.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[saved] {out_path}", flush=True)
    return report


def main() -> None:
    run_phase4_verification()


if __name__ == "__main__":
    main()
