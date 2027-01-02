"""Validation and 2020-2024 diff script for the extracted 2005-2024 OptionMetrics NDX CSVs.

Leaves existing 2020-2024 data/raw/, data/processed/, and results/tables/ untouched.
Writes reports to results/tables_2005_2024/.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_20 = PROJECT_ROOT / "data" / "raw_2005_2024"
RAW_OLD = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "results" / "tables_2005_2024"

PERIODS = ("2005_2009", "2010_2014", "2015_2019", "2020_2024")


RAW_COMBINED_FILES: dict[str, Path] = {
    "security_history": RAW_20 / "NDX_Security_Name_History_1996_2012.csv",
    "spot_daily": RAW_20 / "NDX_Security_Prices_2005_2024.csv",
    "dividend_yield": RAW_20 / "NDX_Index_Dividend_Yield_2005_2024.csv",
    "zero_curve": RAW_20 / "NDX_Zero_Coupon_Yield_Curve_2005_2024.csv",
    "forward_curve": RAW_20 / "NDX_Forward_Price_2005_2024.csv",
    "vol_surface_std": RAW_20 / "NDX_Volatility_Surface_2005_2024.csv",
    "option_quotes": RAW_20 / "NDX_Options_Prices_2005_2024.csv",
}


def table_files(table: str) -> list[Path]:
    combined = RAW_COMBINED_FILES[table]
    if combined.exists():
        return [combined]
    return sorted((RAW_20 / table).glob("*.csv"))


def parse_date_series(s: pd.Series, source_name: str) -> tuple[pd.Series, str]:
    """Parse ISO YYYY-MM-DD or DD/MM/YYYY explicitly based on observed strings."""
    sample = s.dropna().astype(str).head(50)
    has_slash = sample.str.contains("/", regex=False).any()
    if has_slash:
        parsed = pd.to_datetime(s, format="%d/%m/%Y", errors="raise")
        return parsed, "%d/%m/%Y"
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="raise")
    return parsed, "%Y-%m-%d"


def load_concat_small(table: str, date_cols: list[str]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    parts = []
    meta = []
    for p in table_files(table):
        df = pd.read_csv(p, low_memory=False)
        fmts = {}
        for dc in date_cols:
            df[dc], fmts[dc] = parse_date_series(df[dc], p.name)
        meta.append(
            {
                "file": p.name,
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "date_formats": fmts,
                "date_sorted_raw": bool(df[date_cols[0]].is_monotonic_increasing),
                "min_date": df[date_cols[0]].min().strftime("%Y-%m-%d"),
                "max_date": df[date_cols[0]].max().strftime("%Y-%m-%d"),
                "unique_dates": int(df[date_cols[0]].nunique()),
            }
        )
        parts.append(df)
    full = pd.concat(parts, ignore_index=True)
    return full, meta


def _basic_profile(name: str, df: pd.DataFrame, pk_cols: list[str], date_col: str = "date") -> dict[str, Any]:
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}
    dups = int(df.duplicated(subset=pk_cols).sum())
    uniq_dates = sorted(df[date_col].dropna().dt.strftime("%Y-%m-%d").unique())
    return {
        "table": name,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "primary_key": pk_cols,
        "duplicate_pk_rows": dups,
        "null_counts": nulls,
        "total_null_cells": int(sum(nulls.values())),
        "date_sorted_concat": bool(df[date_col].is_monotonic_increasing),
        "min_date": uniq_dates[0] if uniq_dates else None,
        "max_date": uniq_dates[-1] if uniq_dates else None,
        "unique_dates": len(uniq_dates),
        "_date_set": set(uniq_dates),
    }


def _diff_small_table(
    name: str,
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    pk_cols: list[str],
    date_cols: list[str],
) -> dict[str, Any]:
    """Compare existing 2020-2024 CSV against new 2020-2024 CSV on overlapping columns."""
    common_cols = [c for c in old_df.columns if c in new_df.columns]
    added_cols = [c for c in new_df.columns if c not in old_df.columns]
    removed_cols = [c for c in old_df.columns if c not in new_df.columns]

    o = old_df[common_cols].copy()
    n = new_df[common_cols].copy()
    for dc in date_cols:
        o[dc] = pd.to_datetime(o[dc])
        n[dc] = pd.to_datetime(n[dc])

    o = o.sort_values(pk_cols).reset_index(drop=True)
    n = n.sort_values(pk_cols).reset_index(drop=True)

    o_keys = set(map(tuple, o[pk_cols].astype(str).to_numpy()))
    n_keys = set(map(tuple, n[pk_cols].astype(str).to_numpy()))
    only_old = len(o_keys - n_keys)
    only_new = len(n_keys - o_keys)

    col_diffs: dict[str, Any] = {}
    if only_old == 0 and only_new == 0 and len(o) == len(n):
        for c in common_cols:
            if pd.api.types.is_numeric_dtype(o[c]) or pd.api.types.is_numeric_dtype(n[c]):
                ov = pd.to_numeric(o[c], errors="coerce").to_numpy(dtype=np.float64)
                nv = pd.to_numeric(n[c], errors="coerce").to_numpy(dtype=np.float64)
                both_nan = np.isnan(ov) & np.isnan(nv)
                eq = both_nan | np.isclose(ov, nv, rtol=0.0, atol=1e-9, equal_nan=False)
                n_diff = int(np.sum(~eq))
                if n_diff:
                    max_abs = float(np.nanmax(np.abs(ov[~eq] - nv[~eq]))) if np.any(~np.isnan(ov[~eq] - nv[~eq])) else None
                    col_diffs[c] = {"diff_rows": n_diff, "max_abs_diff": max_abs}
            else:
                os_ = o[c].fillna("__NA__").astype(str)
                ns_ = n[c].fillna("__NA__").astype(str)
                n_diff = int((os_ != ns_).sum())
                if n_diff:
                    col_diffs[c] = {"diff_rows": n_diff}
    else:
        # Compare on inner join of PKs
        m = o.merge(n, on=pk_cols, suffixes=("_old", "_new"), how="inner")
        for c in common_cols:
            if c in pk_cols:
                continue
            oc, nc = f"{c}_old", f"{c}_new"
            if pd.api.types.is_numeric_dtype(m[oc]) or pd.api.types.is_numeric_dtype(m[nc]):
                ov = pd.to_numeric(m[oc], errors="coerce").to_numpy(dtype=np.float64)
                nv = pd.to_numeric(m[nc], errors="coerce").to_numpy(dtype=np.float64)
                both_nan = np.isnan(ov) & np.isnan(nv)
                eq = both_nan | np.isclose(ov, nv, rtol=0.0, atol=1e-9, equal_nan=False)
                n_diff = int(np.sum(~eq))
                if n_diff:
                    diff_arr = np.abs(ov[~eq] - nv[~eq])
                    max_abs = float(np.nanmax(diff_arr)) if np.any(~np.isnan(diff_arr)) else None
                    col_diffs[c] = {"diff_rows_on_shared_pk": n_diff, "max_abs_diff": max_abs}
            else:
                os_ = m[oc].fillna("__NA__").astype(str)
                ns_ = m[nc].fillna("__NA__").astype(str)
                n_diff = int((os_ != ns_).sum())
                if n_diff:
                    col_diffs[c] = {"diff_rows_on_shared_pk": n_diff}

    return {
        "table": name,
        "old_rows": int(len(o)),
        "new_rows": int(len(n)),
        "old_cols": int(old_df.shape[1]),
        "new_cols": int(new_df.shape[1]),
        "added_cols": added_cols,
        "removed_cols": removed_cols,
        "pk_only_in_old": only_old,
        "pk_only_in_new": only_new,
        "exact_value_match_on_common_cols": (only_old == 0 and only_new == 0 and len(o) == len(n) and not col_diffs),
        "column_diffs": col_diffs,
    }


def _validate_options_all_files(
    fwd_keys_3: set[tuple[str, str, int]],
    fwd_keys_2: set[tuple[str, str]],
    chunksize: int = 1_000_000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = 0
    null_counts: Counter[str] = Counter()
    secids: Counter[str] = Counter()
    symbol_flags: Counter[str] = Counter()
    raw_roots: Counter[str] = Counter()
    derived_roots_sample: Counter[str] = Counter()
    cp_flags: Counter[str] = Counter()
    am_flags: Counter[int] = Counter()
    exp_ind: Counter[str] = Counter()
    ex_styles: Counter[str] = Counter()
    contract_sizes: Counter[int] = Counter()
    ss_flags: Counter[int] = Counter()
    index_flags: Counter[int] = Counter()
    issuers: Counter[str] = Counter()
    div_convs: Counter[str] = Counter()
    date_set: set[str] = set()
    zero_bid = 0
    neg_bid = 0
    neg_ask = 0
    neg_vol = 0
    neg_oi = 0
    exdate_lt_date = 0
    zero_vol = 0
    zero_oi = 0
    crossed = 0
    locked = 0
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
    exact_dup_pk = 0
    non_contig_date_reappear = 0
    closed_dates: set[str] = set()
    seen_optionids_by_date: dict[str, set[int]] = {}
    file_stats: list[dict[str, Any]] = []
    rows_by_year: Counter[int] = Counter()
    am_by_year: Counter[tuple[int, int]] = Counter()
    symflag_by_year: Counter[tuple[int, str]] = Counter()

    for p in table_files("option_quotes"):
        f_rows = 0
        f_min = "9999-99-99"
        f_max = "0000-00-00"
        f_dates: set[str] = set()
        f_sorted = True
        f_prev_last = ""
        f_dup = 0
        f_unmatched_3 = 0
        f_t0 = time.time()

        reader = pd.read_csv(p, chunksize=chunksize, low_memory=False)
        for chunk in reader:
            if not cols:
                cols = list(chunk.columns)
            n = len(chunk)
            rows += n
            f_rows += n

            for c in cols:
                cn = int(chunk[c].isna().sum())
                if cn:
                    null_counts[c] += cn

            d_str = chunk["date"].astype(str)
            e_str = chunk["exdate"].astype(str)
            if f_prev_last and d_str.iloc[0] < f_prev_last:
                f_sorted = False
            if not d_str.is_monotonic_increasing:
                f_sorted = False
            f_prev_last = d_str.iloc[-1]

            if prev_last_date and d_str.iloc[0] < prev_last_date:
                is_date_sorted = False
            if not d_str.is_monotonic_increasing:
                is_date_sorted = False
            prev_last_date = d_str.iloc[-1]

            d_uniq = d_str.unique()
            date_set.update(d_uniq)
            f_dates.update(d_uniq)
            cmin, cmax = d_uniq.min(), d_uniq.max()
            min_date = min(min_date, cmin)
            max_date = max(max_date, cmax)
            f_min = min(f_min, cmin)
            f_max = max(f_max, cmax)

            # Check non-contiguous date reappearance + exact (date, optionid) dups
            active_dates = set(d_uniq)
            for dv in active_dates:
                if dv in closed_dates:
                    non_contig_date_reappear += 1
            for old_d in [k for k in seen_optionids_by_date if k not in active_dates]:
                closed_dates.add(old_d)
                del seen_optionids_by_date[old_d]
            for dt_val, oid_grp in chunk.groupby(d_str, sort=False)["optionid"]:
                seen = seen_optionids_by_date.setdefault(dt_val, set())
                vals = oid_grp.to_numpy(dtype=np.int64)
                uvals = np.unique(vals)
                dups_here = len(vals) - len(uvals)
                exact_dup_pk += dups_here
                f_dup += dups_here
                for oid in uvals:
                    oi = int(oid)
                    if oi in seen:
                        exact_dup_pk += 1
                        f_dup += 1
                    else:
                        seen.add(oi)

            yr_s = d_str.str.slice(0, 4).astype(int)
            rows_by_year.update(yr_s.value_counts().to_dict())
            am_arr = chunk["am_settlement"].astype(int)
            for (yv, amv), cnt in chunk.assign(_y=yr_s, _am=am_arr).groupby(["_y", "_am"]).size().items():
                am_by_year[(int(yv), int(amv))] += int(cnt)
            sf_s = chunk["symbol_flag"].fillna("NULL").astype(str)
            for (yv, sfv), cnt in chunk.assign(_y=yr_s, _sf=sf_s).groupby(["_y", "_sf"]).size().items():
                symflag_by_year[(int(yv), str(sfv))] += int(cnt)

            secids.update(chunk["secid"].astype(str).value_counts().to_dict())
            symbol_flags.update(sf_s.value_counts().to_dict())
            raw_roots.update(chunk["root"].fillna("").astype(str).value_counts().to_dict())
            # Derived root: for symbol_flag==1 (OSI), split on whitespace; for symbol_flag==0 (legacy OPRA), split on '.'
            is_osi = sf_s == "1"
            droot = pd.Series(
                np.where(
                    is_osi,
                    chunk["symbol"].astype(str).str.split().str[0],
                    chunk["symbol"].astype(str).str.split(".").str[0],
                )
            )
            derived_roots_sample.update(droot.value_counts().to_dict())
            cp_flags.update(chunk["cp_flag"].astype(str).value_counts().to_dict())
            am_flags.update(am_arr.value_counts().to_dict())
            exp_ind.update(chunk["expiry_indicator"].fillna("").astype(str).value_counts().to_dict())
            ex_styles.update(chunk["exercise_style"].fillna("NULL").astype(str).value_counts().to_dict())
            contract_sizes.update(chunk["contract_size"].fillna(-1).astype(int).value_counts().to_dict())
            ss_flags.update(chunk["ss_flag"].fillna(-1).astype(int).value_counts().to_dict())
            index_flags.update(chunk["index_flag"].fillna(-1).astype(int).value_counts().to_dict())
            issuers.update(chunk["issuer"].fillna("NULL").astype(str).value_counts().to_dict())
            div_convs.update(chunk["div_convention"].fillna("NULL").astype(str).value_counts().to_dict())

            bid = chunk["best_bid"].to_numpy(dtype=np.float64)
            ask = chunk["best_offer"].to_numpy(dtype=np.float64)
            vol = chunk["volume"].to_numpy(dtype=np.float64)
            oi = chunk["open_interest"].to_numpy(dtype=np.float64)
            stk = chunk["strike_price"].to_numpy(dtype=np.float64)
            iv = chunk["impl_volatility"].to_numpy(dtype=np.float64)

            zero_bid += int(np.sum(bid == 0))
            neg_bid += int(np.sum(bid < 0))
            neg_ask += int(np.sum(ask < 0))
            neg_vol += int(np.sum(vol < 0))
            neg_oi += int(np.sum(oi < 0))
            exdate_lt_date += int(np.sum(e_str.to_numpy() < d_str.to_numpy()))
            zero_vol += int(np.sum(vol == 0))
            zero_oi += int(np.sum(oi == 0))
            crossed += int(np.sum(bid > ask))
            locked += int(np.sum(bid == ask))
            strike_min = min(strike_min, float(np.nanmin(stk)))
            strike_max = max(strike_max, float(np.nanmax(stk)))
            iv_valid = iv[~np.isnan(iv)]
            if len(iv_valid):
                iv_min = min(iv_min, float(iv_valid.min()))
                iv_max = max(iv_max, float(iv_valid.max()))

            combos = chunk.assign(_d=d_str, _e=e_str, _am=am_arr).groupby(
                ["_d", "_e", "_am"], sort=False
            ).size()
            for (dv, ev, amv), cnt in combos.items():
                ci = int(cnt)
                if (dv, ev, int(amv)) in fwd_keys_3:
                    matched_3 += ci
                else:
                    f_unmatched_3 += ci
                    if len(unmatched_3_samples) < 20:
                        unmatched_3_samples.append(
                            {"file": p.name, "date": dv, "exdate": ev, "am_settlement": int(amv), "count": ci}
                        )
                if (dv, ev) in fwd_keys_2:
                    matched_2 += ci

            print(f"[validate option_quotes] {p.name}: {f_rows:,} file rows | {rows:,} total", flush=True)

        file_stats.append(
            {
                "file": p.name,
                "rows": f_rows,
                "min_date": f_min,
                "max_date": f_max,
                "unique_dates": len(f_dates),
                "date_sorted": f_sorted,
                "duplicate_pk_rows": f_dup,
                "unmatched_3col_rows": f_unmatched_3,
                "elapsed_s": round(time.time() - f_t0, 2),
            }
        )

    null_full = {c: int(null_counts.get(c, 0)) for c in cols}
    profile = {
        "table": "option_quotes",
        "rows": int(rows),
        "cols": len(cols),
        "columns": cols,
        "primary_key": ["date", "optionid"],
        "duplicate_pk_rows": int(exact_dup_pk),
        "non_contiguous_date_reappearances": int(non_contig_date_reappear),
        "null_counts": null_full,
        "total_null_cells": int(sum(null_full.values())),
        "date_sorted_concat": bool(is_date_sorted),
        "min_date": min_date,
        "max_date": max_date,
        "unique_dates": len(date_set),
        "_date_set": date_set,
        "rows_by_year": {str(k): int(rows_by_year[k]) for k in sorted(rows_by_year)},
        "am_settlement_by_year": {
            f"{y}": {
                "am_0": int(am_by_year.get((y, 0), 0)),
                "am_1": int(am_by_year.get((y, 1), 0)),
            }
            for y in sorted(rows_by_year)
        },
        "symbol_flag_by_year": {
            f"{y}": {sf: int(cnt) for (yy, sf), cnt in sorted(symflag_by_year.items()) if yy == y}
            for y in sorted(rows_by_year)
        },
        "identifiers": {
            "secid": dict(secids),
            "symbol_flag": dict(symbol_flags),
            "raw_root_col": dict(raw_roots.most_common(30)),
            "derived_root": dict(derived_roots_sample.most_common(30)),
            "cp_flag": dict(cp_flags),
            "am_settlement": {str(k): int(v) for k, v in am_flags.items()},
            "expiry_indicator": dict(exp_ind),
            "exercise_style": dict(ex_styles),
            "contract_size": {str(k): int(v) for k, v in contract_sizes.items()},
            "ss_flag": {str(k): int(v) for k, v in ss_flags.items()},
            "index_flag": {str(k): int(v) for k, v in index_flags.items()},
            "issuer": dict(issuers),
            "div_convention": dict(div_convs),
        },
        "quote_quality": {
            "zero_bid": zero_bid,
            "neg_bid": neg_bid,
            "neg_ask": neg_ask,
            "neg_vol": neg_vol,
            "neg_oi": neg_oi,
            "exdate_lt_date": exdate_lt_date,
            "zero_volume": zero_vol,
            "zero_oi": zero_oi,
            "crossed_bid_gt_ask": crossed,
            "locked_bid_eq_ask": locked,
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
    return profile, file_stats


def _diff_options_2020_2024(chunksize: int = 1_000_000) -> dict[str, Any]:
    """Stream existing Options_Prices.csv and new 2020_2024 option_quotes CSV day-by-day and compare."""
    old_path = RAW_OLD / "Options_Prices.csv"
    combined_opt = RAW_COMBINED_FILES["option_quotes"]
    new_path = combined_opt if combined_opt.exists() else sorted((RAW_20 / "option_quotes").glob("*2020_2024*.csv"))[0]

    old_hdr = pd.read_csv(old_path, nrows=0).columns.tolist()
    new_hdr = pd.read_csv(new_path, nrows=0).columns.tolist()
    common_cols = [c for c in old_hdr if c in new_hdr]
    added_cols = [c for c in new_hdr if c not in old_hdr]
    removed_cols = [c for c in old_hdr if c not in new_hdr]

    def _day_gen(path: Path, cols: list[str]):
        carry: pd.DataFrame | None = None
        for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
            if path == RAW_COMBINED_FILES["option_quotes"]:
                chunk = chunk[chunk["date"] >= "2020-01-01"]
                if chunk.empty:
                    continue
            if carry is not None:
                chunk = pd.concat([carry, chunk], ignore_index=True)
                carry = None
            last_d = chunk["date"].iloc[-1]
            # Keep last date in carry so every yielded batch has complete dates
            mask_last = chunk["date"] == last_d
            carry = chunk.loc[mask_last].copy()
            done = chunk.loc[~mask_last]
            if not done.empty:
                for d, g in done.groupby("date", sort=True):
                    yield str(d), g
        if carry is not None and not carry.empty:
            for d, g in carry.groupby("date", sort=True):
                yield str(d), g

    old_gen = _day_gen(old_path, common_cols)
    new_gen = _day_gen(new_path, common_cols)

    o_item = next(old_gen, None)
    n_item = next(new_gen, None)

    old_rows = 0
    new_rows = 0
    days_compared = 0
    only_old_days: list[str] = []
    only_new_days: list[str] = []
    pk_only_old = 0
    pk_only_new = 0
    pk_diff_dates: list[dict[str, Any]] = []
    col_diff_counts: Counter[str] = Counter()
    col_max_abs: dict[str, float] = {}
    sample_diffs: list[dict[str, Any]] = []

    while o_item is not None or n_item is not None:
        if n_item is None or (o_item is not None and o_item[0] < n_item[0]):
            only_old_days.append(o_item[0])
            old_rows += len(o_item[1])
            o_item = next(old_gen, None)
            continue
        if o_item is None or n_item[0] < o_item[0]:
            only_new_days.append(n_item[0])
            new_rows += len(n_item[1])
            n_item = next(new_gen, None)
            continue

        d, od = o_item
        _, nd = n_item
        old_rows += len(od)
        new_rows += len(nd)
        days_compared += 1

        od = od.sort_values("optionid").reset_index(drop=True)
        nd = nd.sort_values("optionid").reset_index(drop=True)

        o_ids = od["optionid"].to_numpy(dtype=np.int64)
        n_ids = nd["optionid"].to_numpy(dtype=np.int64)
        if np.array_equal(o_ids, n_ids):
            for c in common_cols:
                if c in ("date", "optionid"):
                    continue
                if pd.api.types.is_numeric_dtype(od[c]) or pd.api.types.is_numeric_dtype(nd[c]):
                    ov = pd.to_numeric(od[c], errors="coerce").to_numpy(dtype=np.float64)
                    nv = pd.to_numeric(nd[c], errors="coerce").to_numpy(dtype=np.float64)
                    both_nan = np.isnan(ov) & np.isnan(nv)
                    eq = both_nan | np.isclose(ov, nv, rtol=0.0, atol=1e-9, equal_nan=False)
                    ndiff = int(np.sum(~eq))
                    if ndiff:
                        col_diff_counts[c] += ndiff
                        da = np.abs(ov[~eq] - nv[~eq])
                        if np.any(~np.isnan(da)):
                            ma = float(np.nanmax(da))
                            col_max_abs[c] = max(col_max_abs.get(c, 0.0), ma)
                        if len(sample_diffs) < 10:
                            idx0 = int(np.flatnonzero(~eq)[0])
                            sample_diffs.append({"date": d, "col": c, "optionid": int(o_ids[idx0]), "old": None if np.isnan(ov[idx0]) else float(ov[idx0]), "new": None if np.isnan(nv[idx0]) else float(nv[idx0])})
                else:
                    os_ = od[c].fillna("__NA__").astype(str).to_numpy()
                    ns_ = nd[c].fillna("__NA__").astype(str).to_numpy()
                    eq = os_ == ns_
                    ndiff = int(np.sum(~eq))
                    if ndiff:
                        col_diff_counts[c] += ndiff
                        if len(sample_diffs) < 10:
                            idx0 = int(np.flatnonzero(~eq)[0])
                            sample_diffs.append({"date": d, "col": c, "optionid": int(o_ids[idx0]), "old": os_[idx0], "new": ns_[idx0]})
        else:
            oset = set(o_ids.tolist())
            nset = set(n_ids.tolist())
            oo = len(oset - nset)
            nn = len(nset - oset)
            pk_only_old += oo
            pk_only_new += nn
            if len(pk_diff_dates) < 20:
                pk_diff_dates.append({"date": d, "old_n": len(od), "new_n": len(nd), "only_old": oo, "only_new": nn})

        if days_compared % 250 == 0:
            print(f"[diff options 2020-2024] {days_compared} days compared ({old_rows:,} vs {new_rows:,} rows)", flush=True)

        o_item = next(old_gen, None)
        n_item = next(new_gen, None)

    return {
        "table": "option_quotes",
        "old_rows": old_rows,
        "new_rows": new_rows,
        "old_cols": len(old_hdr),
        "new_cols": len(new_hdr),
        "added_cols": added_cols,
        "removed_cols": removed_cols,
        "days_compared": days_compared,
        "days_only_in_old": only_old_days,
        "days_only_in_new": only_new_days,
        "pk_only_in_old": pk_only_old,
        "pk_only_in_new": pk_only_new,
        "pk_diff_dates_sample": pk_diff_dates,
        "exact_value_match_on_common_cols": (
            old_rows == new_rows
            and not only_old_days
            and not only_new_days
            and pk_only_old == 0
            and pk_only_new == 0
            and not col_diff_counts
        ),
        "column_diffs": {
            c: {"diff_rows": int(cnt), **({"max_abs_diff": col_max_abs[c]} if c in col_max_abs else {})}
            for c, cnt in sorted(col_diff_counts.items())
        },
        "sample_diffs": sample_diffs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sec_hist, sec_meta = load_concat_small("security_history", ["effect_date"])
    spot, spot_meta = load_concat_small("spot_daily", ["date"])
    dy, dy_meta = load_concat_small("dividend_yield", ["date"])
    zc, zc_meta = load_concat_small("zero_curve", ["date"])
    fwd, fwd_meta = load_concat_small("forward_curve", ["date", "expiration"])
    vs, vs_meta = load_concat_small("vol_surface_std", ["date"])

    file_metadata = {
        "security_history": sec_meta,
        "spot_daily": spot_meta,
        "dividend_yield": dy_meta,
        "zero_curve": zc_meta,
        "forward_curve": fwd_meta,
        "vol_surface_std": vs_meta,
    }

    profiles: dict[str, dict[str, Any]] = {
        "security_history": _basic_profile("security_history", sec_hist, ["secid", "effect_date"], date_col="effect_date"),
        "spot_daily": _basic_profile("spot_daily", spot, ["date"]),
        "dividend_yield": _basic_profile("dividend_yield", dy, ["date"]),
        "zero_curve": _basic_profile("zero_curve", zc, ["date", "days"]),
        "forward_curve": _basic_profile("forward_curve", fwd, ["date", "expiration", "AMSettlement"]),
        "vol_surface_std": _basic_profile("vol_surface_std", vs, ["date", "days", "delta", "cp_flag"]),
    }

    fwd_d = fwd["date"].dt.strftime("%Y-%m-%d")
    fwd_e = fwd["expiration"].dt.strftime("%Y-%m-%d")
    fwd_am = fwd["AMSettlement"].astype(int)
    fwd_keys_3 = set(zip(fwd_d, fwd_e, fwd_am))
    fwd_keys_2 = set(zip(fwd_d, fwd_e))
    shared_am_pm_pairs = int((fwd.groupby(["date", "expiration"])["AMSettlement"].nunique() > 1).sum())

    opt_prof, opt_meta = _validate_options_all_files(fwd_keys_3, fwd_keys_2)
    profiles["option_quotes"] = opt_prof
    file_metadata["option_quotes"] = opt_meta

    # Cross-table date alignment
    ref_dates = profiles["spot_daily"]["_date_set"]
    date_alignment: dict[str, Any] = {}
    for name in ("spot_daily", "dividend_yield", "zero_curve", "forward_curve", "vol_surface_std", "option_quotes"):
        ds_cur = profiles[name]["_date_set"]
        missing = sorted(ref_dates - ds_cur)
        extra = sorted(ds_cur - ref_dates)
        date_alignment[name] = {
            "unique_dates": len(ds_cur),
            "missing_vs_spot": len(missing),
            "extra_vs_spot": len(extra),
            "exact_match": ds_cur == ref_dates,
            "missing_sample": missing[:10],
            "extra_sample": extra[:10],
        }

    # Zero curve tenor count transitions across 2005-2024
    zc_sorted = zc.sort_values(["date", "days"])
    zc_counts = zc_sorted.groupby("date")["days"].nunique()
    zc_sig = (
        zc_sorted.assign(_p=zc_sorted["days"].astype(str) + ":" + zc_sorted["rate"].round(6).astype(str))
        .groupby("date", sort=True)["_p"]
        .agg("|".join)
    )
    stale_dates = zc_sig.index[zc_sig == zc_sig.shift(1)].strftime("%Y-%m-%d").tolist()
    pre_break = zc_counts[zc_counts.index < pd.Timestamp("2021-12-08")]
    post_break = zc_counts[zc_counts.index >= pd.Timestamp("2021-12-08")]
    zc_by_year = {
        str(y): {str(k): int(v) for k, v in grp.value_counts().sort_index().items()}
        for y, grp in zc_counts.groupby(zc_counts.index.year)
    }

    # Dividend yield zero-clamped summary
    dy_sorted = dy.sort_values("date")
    dy_zero_dates = dy_sorted.loc[dy_sorted["rate"] == 0.0, "date"]
    dy_zero_by_year = {str(k): int(v) for k, v in dy_zero_dates.dt.year.value_counts().sort_index().items()}

    # Vol surface grid summary
    vs_null_by_day = vs.groupby("date")["impl_volatility"].apply(lambda s: float(s.isna().mean()))
    vs_full_missing_dates = vs_null_by_day[vs_null_by_day > 0.5].index.strftime("%Y-%m-%d").tolist()

    # Build summary table and clean internal sets
    summary_rows = []
    for name, p in profiles.items():
        summary_rows.append(
            {
                "table": name,
                "rows": p["rows"],
                "cols": p["cols"],
                "min_date": p["min_date"],
                "max_date": p["max_date"],
                "unique_dates": p["unique_dates"],
                "date_sorted_concat": p["date_sorted_concat"],
                "total_null_cells": p["total_null_cells"],
                "duplicate_pk_rows": p["duplicate_pk_rows"],
            }
        )
        p.pop("_date_set", None)

    report = {
        "summary_table": summary_rows,
        "file_metadata": file_metadata,
        "date_alignment": date_alignment,
        "identifiers": {
            "security_history": sec_hist.assign(effect_date=sec_hist["effect_date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
            "spot_daily_secids": {str(k): int(v) for k, v in spot["secid"].value_counts().items()},
            "dividend_yield_secids": {str(k): int(v) for k, v in dy["secid"].value_counts().items()},
            "forward_curve_secids": {str(k): int(v) for k, v in fwd["secid"].value_counts().items()},
            "vol_surface_secids": {str(k): int(v) for k, v in vs["secid"].value_counts().items()},
            "option_quotes": opt_prof["identifiers"],
        },
        "units_and_conventions": {
            "zero_curve": {
                "rate_min_pct": float(zc["rate"].min()),
                "rate_max_pct": float(zc["rate"].max()),
                "days_min": int(zc["days"].min()),
                "days_max": int(zc["days"].max()),
                "pre_2021_12_08_days": int(len(pre_break)),
                "pre_2021_12_08_tenors": {str(k): int(v) for k, v in pre_break.value_counts().sort_index().items()},
                "post_2021_12_08_days": int(len(post_break)),
                "post_2021_12_08_tenors": {str(k): int(v) for k, v in post_break.value_counts().sort_index().items()},
                "tenors_by_year": zc_by_year,
                "stale_repeat_days_count": len(stale_dates),
                "stale_repeat_dates_sample": stale_dates[:20],
            },
            "dividend_yield": {
                "rate_min_pct": float(dy["rate"].min()),
                "rate_max_pct": float(dy["rate"].max()),
                "zero_rate_rows": int(len(dy_zero_dates)),
                "zero_rate_by_year": dy_zero_by_year,
            },
            "vol_surface_std": {
                "days_grid": sorted(int(x) for x in vs["days"].unique()),
                "delta_grid": sorted(int(x) for x in vs["delta"].unique()),
                "cp_flag_counts": vs["cp_flag"].value_counts().to_dict(),
                "null_iv_rows": int(vs["impl_volatility"].isna().sum()),
                "null_iv_pct": round(100.0 * float(vs["impl_volatility"].isna().mean()), 3),
                "missing_gt50pct_dates_count": len(vs_full_missing_dates),
                "missing_gt50pct_dates": vs_full_missing_dates,
            },
            "forward_curve": {
                "am_settlement_counts": {str(k): int(v) for k, v in fwd["AMSettlement"].value_counts().items()},
                "shared_am_pm_pairs": shared_am_pm_pairs,
                "forward_price_min": float(fwd["ForwardPrice"].min()),
                "forward_price_max": float(fwd["ForwardPrice"].max()),
            },
            "option_quotes": opt_prof["quote_quality"],
        },
        "join_integrity": {
            "forward_shared_am_pm_date_exdate_pairs": shared_am_pm_pairs,
            "options_to_forward_3col_matched_pct": opt_prof["join_to_forward"]["matched_3col_pct"],
            "options_to_forward_3col_unmatched_rows": opt_prof["join_to_forward"]["unmatched_3col_rows"],
            "options_to_forward_2col_matched_pct": opt_prof["join_to_forward"]["matched_2col_pct"],
        },
        "tables": profiles,
    }

    val_json = OUT_DIR / "validation_report_2005_2024.json"
    val_csv = OUT_DIR / "summary_2005_2024.csv"
    val_json.write_text(json.dumps(report, indent=2))
    pd.DataFrame(summary_rows).to_csv(val_csv, index=False)
    print(f"[saved] {val_json}", flush=True)
    print(f"[saved] {val_csv}", flush=True)

    # Diff 2020-2024 against existing data/raw/
    print("\n=== Running 2020-2024 diff vs existing data/raw/ ===", flush=True)
    diffs = {
        "security_history": _diff_small_table(
            "security_history",
            pd.read_csv(RAW_OLD / "Security_Name_History.csv"),
            sec_hist,
            ["secid", "effect_date"],
            ["effect_date"],
        ),
        "spot_daily": _diff_small_table(
            "spot_daily",
            pd.read_csv(RAW_OLD / "Security_Prices.csv"),
            spot[spot["date"] >= "2020-01-01"],
            ["date"],
            ["date"],
        ),
        "dividend_yield": _diff_small_table(
            "dividend_yield",
            pd.read_csv(RAW_OLD / "Index_Dividend_Yield.csv"),
            dy[dy["date"] >= "2020-01-01"],
            ["date"],
            ["date"],
        ),
        "zero_curve": _diff_small_table(
            "zero_curve",
            pd.read_csv(RAW_OLD / "Zero_Coupon_Yield_curve.csv"),
            zc[zc["date"] >= "2020-01-01"],
            ["date", "days"],
            ["date"],
        ),
        "forward_curve": _diff_small_table(
            "forward_curve",
            pd.read_csv(RAW_OLD / "Forward_Price.csv"),
            fwd[fwd["date"] >= "2020-01-01"],
            ["date", "expiration", "AMSettlement"],
            ["date", "expiration"],
        ),
        "vol_surface_std": _diff_small_table(
            "vol_surface_std",
            pd.read_csv(RAW_OLD / "Volatility_Surface.csv"),
            vs[vs["date"] >= "2020-01-01"],
            ["date", "days", "delta", "cp_flag"],
            ["date"],
        ),
        "option_quotes": _diff_options_2020_2024(),
    }
    diff_path = OUT_DIR / "diff_2020_2024_vs_existing.json"
    diff_path.write_text(json.dumps(diffs, indent=2))
    print(f"[saved] {diff_path} (total elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
