"""Phase 3 full-file validation across all 7 WRDS OptionMetrics NDX datasets.

Checks:
  1. File dimensions and column names
  2. Date coverage and exact cross-table alignment
  3. Missing values
  4. Duplicate observations on natural primary keys
  5. Security identifiers (secid, ticker, cusip, symbol root)
  6. Units and conventions (rate scales, strike scale, AM/PM, grid break, stale days)
  7. Safe join integrity (without erroneous many-to-many or unmatched keys)
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.data_loading import (
    RAW_FILES,
    RESULTS_TABLES,
    iter_raw_option_quotes,
    load_raw_dividend_yield,
    load_raw_forward_curve,
    load_raw_security_history,
    load_raw_spot_daily,
    load_raw_vol_surface_std,
    load_raw_zero_curve,
)


def _date_stats(dates: pd.Series) -> dict[str, Any]:
    s = pd.to_datetime(dates)
    uniq = sorted(s.dropna().dt.strftime("%Y-%m-%d").unique())
    return {
        "min_date": uniq[0] if uniq else None,
        "max_date": uniq[-1] if uniq else None,
        "unique_dates": len(uniq),
        "_date_set": set(uniq),
    }


def _basic_table_profile(
    name: str,
    df: pd.DataFrame,
    pk_cols: list[str],
    date_col: str = "date",
) -> dict[str, Any]:
    nulls = {col: int(df[col].isna().sum()) for col in df.columns}
    dups = int(df.duplicated(subset=pk_cols).sum())
    dstats = _date_stats(df[date_col])
    return {
        "table": name,
        "filename": RAW_FILES[name].name,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "primary_key": pk_cols,
        "duplicate_pk_rows": dups,
        "null_counts": nulls,
        "total_null_cells": int(sum(nulls.values())),
        "date_sorted": bool(df[date_col].is_monotonic_increasing),
        "min_date": dstats["min_date"],
        "max_date": dstats["max_date"],
        "unique_dates": dstats["unique_dates"],
        "_date_set": dstats["_date_set"],
    }


def _validate_options_full(
    fwd_keys_3: set[tuple[str, str, int]],
    fwd_keys_2: set[tuple[str, str]],
    chunksize: int = 1_000_000,
) -> dict[str, Any]:
    """Stream all ~20.7M rows of Options_Prices.csv for exact validation."""
    rows = 0
    null_counts: Counter[str] = Counter()
    secids: Counter[str] = Counter()
    roots: Counter[str] = Counter()
    cp_flags: Counter[str] = Counter()
    am_flags: Counter[int] = Counter()
    exp_ind: Counter[str] = Counter()
    ex_styles: Counter[str] = Counter()
    contract_sizes: Counter[int] = Counter()
    ss_flags: Counter[int] = Counter()
    index_flags: Counter[int] = Counter()
    issuers: Counter[str] = Counter()
    date_set: set[str] = set()
    dup_pk_in_chunk = 0
    prev_tail_keys: set[tuple[str, int]] = set()
    dup_pk_across_boundary = 0
    zero_bid = 0
    zero_vol = 0
    zero_oi = 0
    crossed = 0
    bid_eq_ask = 0
    neg_bid = 0
    matched_3 = 0
    matched_2 = 0
    unmatched_3_samples: list[dict[str, Any]] = []
    strike_min = np.inf
    strike_max = -np.inf
    iv_min = np.inf
    iv_max = -np.inf
    cols: list[str] = []
    min_date = "9999-99-99"
    max_date = "0000-00-00"
    is_date_sorted = True
    prev_last_date = ""
    chunk_num = 0
    # Track exact (date, optionid) uniqueness per date (memory-safe since sorted by date)
    seen_optionids_by_date: dict[str, set[int]] = {}
    exact_dup_pk = 0

    for chunk in iter_raw_option_quotes(chunksize=chunksize):
        chunk_num += 1
        if not cols:
            cols = list(chunk.columns)
        n = len(chunk)
        rows += n

        for col in cols:
            c_null = int(chunk[col].isna().sum())
            if c_null:
                null_counts[col] += c_null

        d_str = chunk["date"].astype(str)
        e_str = chunk["exdate"].astype(str)
        if prev_last_date and d_str.iloc[0] < prev_last_date:
            is_date_sorted = False
        if not d_str.is_monotonic_increasing:
            is_date_sorted = False
        prev_last_date = d_str.iloc[-1]

        d_uniq = d_str.unique()
        date_set.update(d_uniq)
        c_min_d = d_uniq.min()
        c_max_d = d_uniq.max()
        if c_min_d < min_date:
            min_date = c_min_d
        if c_max_d > max_date:
            max_date = c_max_d

        # Exact PK check for (date, optionid) keeping only active dates in memory
        active_dates = set(d_uniq)
        for old_d in [k for k in seen_optionids_by_date if k not in active_dates]:
            del seen_optionids_by_date[old_d]
        for dt_val, oid_grp in chunk.groupby(d_str, sort=False)["optionid"]:
            seen = seen_optionids_by_date.setdefault(dt_val, set())
            vals = oid_grp.to_numpy(dtype=np.int64)
            uvals = np.unique(vals)
            exact_dup_pk += len(vals) - len(uvals)
            for oid in uvals:
                oi = int(oid)
                if oi in seen:
                    exact_dup_pk += 1
                else:
                    seen.add(oi)

        # Identifiers / constants
        secids.update(chunk["secid"].astype(str).value_counts().to_dict())
        roots.update(chunk["symbol"].str.split().str[0].value_counts().to_dict())
        cp_flags.update(chunk["cp_flag"].astype(str).value_counts().to_dict())
        am_flags.update(chunk["am_settlement"].astype(int).value_counts().to_dict())
        exp_ind.update(chunk["expiry_indicator"].fillna("").astype(str).value_counts().to_dict())
        ex_styles.update(chunk["exercise_style"].astype(str).value_counts().to_dict())
        contract_sizes.update(chunk["contract_size"].astype(int).value_counts().to_dict())
        ss_flags.update(chunk["ss_flag"].astype(int).value_counts().to_dict())
        index_flags.update(chunk["index_flag"].astype(int).value_counts().to_dict())
        issuers.update(chunk["issuer"].astype(str).value_counts().to_dict())

        # Quote quality & ranges
        bid = chunk["best_bid"].to_numpy(dtype=float)
        ask = chunk["best_offer"].to_numpy(dtype=float)
        vol = chunk["volume"].to_numpy(dtype=float)
        oi = chunk["open_interest"].to_numpy(dtype=float)
        stk = chunk["strike_price"].to_numpy(dtype=float)
        iv = chunk["impl_volatility"].to_numpy(dtype=float)

        zero_bid += int(np.sum(bid == 0))
        neg_bid += int(np.sum(bid < 0))
        zero_vol += int(np.sum(vol == 0))
        zero_oi += int(np.sum(oi == 0))
        crossed += int(np.sum(bid > ask))
        bid_eq_ask += int(np.sum(bid == ask))
        strike_min = min(strike_min, float(np.nanmin(stk)))
        strike_max = max(strike_max, float(np.nanmax(stk)))
        iv_valid = iv[~np.isnan(iv)]
        if len(iv_valid):
            iv_min = min(iv_min, float(iv_valid.min()))
            iv_max = max(iv_max, float(iv_valid.max()))

        # Exact join coverage to Forward_Price.csv on unique (date, exdate, am_settlement) combos
        am_arr = chunk["am_settlement"].to_numpy(dtype=int)
        combos = chunk.assign(_d=d_str, _e=e_str, _am=am_arr).groupby(
            ["_d", "_e", "_am"], sort=False
        ).size()
        for (dv, ev, amv), cnt in combos.items():
            cnt_i = int(cnt)
            if (dv, ev, int(amv)) in fwd_keys_3:
                matched_3 += cnt_i
            else:
                if len(unmatched_3_samples) < 10:
                    unmatched_3_samples.append(
                        {"date": dv, "exdate": ev, "am_settlement": int(amv), "count": cnt_i}
                    )
            if (dv, ev) in fwd_keys_2:
                matched_2 += cnt_i

        print(f"[validate option_quotes] chunk {chunk_num}: {rows:,} rows scanned", flush=True)

    null_full = {c: int(null_counts.get(c, 0)) for c in cols}
    return {
        "table": "option_quotes",
        "filename": RAW_FILES["option_quotes"].name,
        "rows": int(rows),
        "cols": len(cols),
        "columns": cols,
        "primary_key": ["date", "optionid"],
        "duplicate_pk_rows": int(exact_dup_pk),
        "null_counts": null_full,
        "total_null_cells": int(sum(null_full.values())),
        "date_sorted": bool(is_date_sorted),
        "min_date": min_date,
        "max_date": max_date,
        "unique_dates": len(date_set),
        "_date_set": date_set,
        "identifiers": {
            "secid": dict(secids),
            "symbol_root": dict(roots),
            "cp_flag": dict(cp_flags),
            "am_settlement": {str(k): int(v) for k, v in am_flags.items()},
            "expiry_indicator": dict(exp_ind),
            "exercise_style": dict(ex_styles),
            "contract_size": {str(k): int(v) for k, v in contract_sizes.items()},
            "ss_flag": {str(k): int(v) for k, v in ss_flags.items()},
            "index_flag": {str(k): int(v) for k, v in index_flags.items()},
            "issuer": dict(issuers),
        },
        "quote_quality": {
            "zero_bid": zero_bid,
            "neg_bid": neg_bid,
            "zero_volume": zero_vol,
            "zero_oi": zero_oi,
            "crossed_bid_gt_ask": crossed,
            "locked_bid_eq_ask": bid_eq_ask,
            "strike_raw_min": strike_min,
            "strike_raw_max": strike_max,
            "iv_min": iv_min,
            "iv_max": iv_max,
        },
        "join_to_forward": {
            "matched_3col_rows": matched_3,
            "unmatched_3col_rows": rows - matched_3,
            "matched_3col_pct": round(100.0 * matched_3 / rows, 6),
            "matched_2col_rows": matched_2,
            "matched_2col_pct": round(100.0 * matched_2 / rows, 6),
            "unmatched_3col_samples": unmatched_3_samples,
        },
    }


def run_full_validation(save: bool = True, chunksize: int = 1_000_000) -> dict[str, Any]:
    """Run all 7 Phase 3 checks across all 7 datasets."""
    sec_hist = load_raw_security_history()
    spot = load_raw_spot_daily()
    dy = load_raw_dividend_yield()
    zc = load_raw_zero_curve()
    fwd = load_raw_forward_curve()
    vs = load_raw_vol_surface_std()

    profiles: dict[str, dict[str, Any]] = {
        "security_history": _basic_table_profile(
            "security_history", sec_hist, ["secid", "effect_date"], date_col="effect_date"
        ),
        "spot_daily": _basic_table_profile("spot_daily", spot, ["date"]),
        "dividend_yield": _basic_table_profile("dividend_yield", dy, ["date"]),
        "zero_curve": _basic_table_profile("zero_curve", zc, ["date", "days"]),
        "forward_curve": _basic_table_profile(
            "forward_curve", fwd, ["date", "expiration", "AMSettlement"]
        ),
        "vol_surface_std": _basic_table_profile(
            "vol_surface_std", vs, ["date", "days", "delta", "cp_flag"]
        ),
    }

    fwd_d = fwd["date"].dt.strftime("%Y-%m-%d")
    fwd_e = fwd["expiration"].dt.strftime("%Y-%m-%d")
    fwd_am = fwd["AMSettlement"].astype(int)
    fwd_keys_3 = set(zip(fwd_d, fwd_e, fwd_am))
    fwd_keys_2 = set(zip(fwd_d, fwd_e))
    shared_am_pm_pairs = int(
        (fwd.groupby(["date", "expiration"])["AMSettlement"].nunique() > 1).sum()
    )

    profiles["option_quotes"] = _validate_options_full(
        fwd_keys_3=fwd_keys_3, fwd_keys_2=fwd_keys_2, chunksize=chunksize
    )

    # Cross-table date alignment (excluding security_history SCD table)
    ref_dates = profiles["spot_daily"]["_date_set"]
    date_alignment: dict[str, dict[str, Any]] = {}
    for name in [
        "spot_daily",
        "dividend_yield",
        "zero_curve",
        "forward_curve",
        "vol_surface_std",
        "option_quotes",
    ]:
        ds_cur = profiles[name]["_date_set"]
        date_alignment[name] = {
            "unique_dates": len(ds_cur),
            "missing_vs_spot": len(ref_dates - ds_cur),
            "extra_vs_spot": len(ds_cur - ref_dates),
            "exact_match": ds_cur == ref_dates,
        }

    # Zero curve regime break & stale repeats
    zc_sorted = zc.sort_values(["date", "days"])
    zc_counts = zc_sorted.groupby("date")["days"].nunique()
    zc_sig = (
        zc_sorted.assign(_p=zc_sorted["days"].astype(str) + ":" + zc_sorted["rate"].round(6).astype(str))
        .groupby("date", sort=True)["_p"]
        .agg("|".join)
    )
    stale_days = int((zc_sig == zc_sig.shift(1)).sum())
    post_break = zc_counts[zc_counts.index >= pd.Timestamp("2021-12-08")]
    pre_break = zc_counts[zc_counts.index < pd.Timestamp("2021-12-08")]

    # Dividend yield details
    dy_zeros = int((dy["rate"] == 0.0).sum())
    dy_zero_dates = sorted(dy.loc[dy["rate"] == 0.0, "date"].dt.strftime("%Y-%m-%d").tolist())

    # Clean internal sets before serialization
    summary_table = []
    for name, p in profiles.items():
        summary_table.append(
            {
                "table": name,
                "filename": p["filename"],
                "rows": p["rows"],
                "cols": p["cols"],
                "min_date": p["min_date"],
                "max_date": p["max_date"],
                "unique_dates": p["unique_dates"],
                "date_sorted": p["date_sorted"],
                "total_null_cells": p["total_null_cells"],
                "duplicate_pk_rows": p["duplicate_pk_rows"],
            }
        )
        p.pop("_date_set", None)

    report = {
        "summary_table": summary_table,
        "date_alignment": date_alignment,
        "identifiers": {
            "security_history": sec_hist.assign(
                effect_date=sec_hist["effect_date"].dt.strftime("%Y-%m-%d")
            ).to_dict(orient="records"),
            "spot_daily_secids": {str(k): int(v) for k, v in spot["secid"].value_counts().items()},
            "dividend_yield_secids": {str(k): int(v) for k, v in dy["secid"].value_counts().items()},
            "forward_curve_secids": {str(k): int(v) for k, v in fwd["secid"].value_counts().items()},
            "vol_surface_secids": {str(k): int(v) for k, v in vs["secid"].value_counts().items()},
            "option_quotes": profiles["option_quotes"]["identifiers"],
        },
        "units_and_conventions": {
            "zero_curve": {
                "rate_unit": "percent (divide by 100)",
                "rate_min_pct": float(zc["rate"].min()),
                "rate_max_pct": float(zc["rate"].max()),
                "days_min": int(zc["days"].min()),
                "days_max": int(zc["days"].max()),
                "pre_2021_12_08_days_count": int(len(pre_break)),
                "pre_2021_12_08_tenors_per_day": {str(k): int(v) for k, v in pre_break.value_counts().sort_index().items()},
                "post_2021_12_08_days_count": int(len(post_break)),
                "post_2021_12_08_tenors_per_day": {str(k): int(v) for k, v in post_break.value_counts().sort_index().items()},
                "stale_repeat_days": stale_days,
            },
            "dividend_yield": {
                "rate_unit": "percent (divide by 100)",
                "rate_min_pct": float(dy["rate"].min()),
                "rate_max_pct": float(dy["rate"].max()),
                "zero_rate_rows": dy_zeros,
                "first_5_zero_dates": dy_zero_dates[:5],
                "last_5_zero_dates": dy_zero_dates[-5:],
            },
            "vol_surface_std": {
                "days_grid": sorted(int(x) for x in vs["days"].unique()),
                "delta_grid": sorted(int(x) for x in vs["delta"].unique()),
                "cp_flag_counts": vs["cp_flag"].value_counts().to_dict(),
                "null_iv_rows": int(vs["impl_volatility"].isna().sum()),
                "null_iv_pct": round(100.0 * float(vs["impl_volatility"].isna().mean()), 3),
            },
            "forward_curve": {
                "am_settlement_counts": {
                    str(k): int(v) for k, v in fwd["AMSettlement"].value_counts().items()
                },
                "forward_price_min": float(fwd["ForwardPrice"].min()),
                "forward_price_max": float(fwd["ForwardPrice"].max()),
            },
            "option_quotes": profiles["option_quotes"]["quote_quality"],
        },
        "join_integrity": {
            "forward_shared_am_pm_date_exdate_pairs": shared_am_pm_pairs,
            "options_to_forward_3col_matched_pct": profiles["option_quotes"]["join_to_forward"][
                "matched_3col_pct"
            ],
            "options_to_forward_3col_unmatched_rows": profiles["option_quotes"]["join_to_forward"][
                "unmatched_3col_rows"
            ],
            "options_to_forward_2col_matched_pct": profiles["option_quotes"]["join_to_forward"][
                "matched_2col_pct"
            ],
        },
        "tables": profiles,
    }

    if save:
        RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_TABLES / "phase3_validation_report.json"
        out_csv = RESULTS_TABLES / "phase3_summary.csv"
        out_json.write_text(json.dumps(report, indent=2))
        pd.DataFrame(summary_table).to_csv(out_csv, index=False)
        print(f"[saved] {out_json}", flush=True)
        print(f"[saved] {out_csv}", flush=True)

    return report


def main() -> None:
    run_full_validation(save=True)


if __name__ == "__main__":
    main()
