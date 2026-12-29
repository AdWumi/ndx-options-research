"""Cleaning and Parquet conversion pipeline for all 7 WRDS NDX OptionMetrics files.

Encodes dataset-specific data-quality rules verified during initial profiling:
  - Index_Dividend_Yield.csv is unsorted by date and has 38 exact-zero rows (e.g. Mar 2020).
  - Zero_Coupon_Yield_curve.csv changes grid on 2021-12-08 (44-46 pts -> fixed 11 pts)
    and has 10 exact carry-forward days; rates are in percent (divide by 100).
  - Forward_Price.csv shares 2,030 (date, expiration) pairs with BOTH AM=0 and AM=1,
    so joins to Options_Prices.csv MUST use (date, exdate, am_settlement).
  - Options_Prices.csv has 100%-null forward_price / am_set_flag columns, strike_price
    scaled by 1,000, mixed NDX (AM) and NDXP (PM) contracts, and crossed/zero-bid quotes.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_loading import (
    DATA_PROCESSED,
    PROCESSED_FILES,
    RESULTS_TABLES,
    iter_raw_option_quotes,
    load_raw_dividend_yield,
    load_raw_forward_curve,
    load_raw_security_history,
    load_raw_spot_daily,
    load_raw_vol_surface_std,
    load_raw_zero_curve,
)

ZERO_CURVE_REGIME_BREAK = pd.Timestamp("2021-12-08")

OPTION_QUOTES_SCHEMA = pa.schema(
    [
        ("date", pa.timestamp("ns")),
        ("exdate", pa.timestamp("ns")),
        ("dte", pa.int32()),
        ("optionid", pa.int64()),
        ("root", pa.string()),
        ("symbol", pa.string()),
        ("cp_flag", pa.string()),
        ("am_settlement", pa.int8()),
        ("expiry_indicator", pa.string()),
        ("strike", pa.float64()),
        ("best_bid", pa.float64()),
        ("best_offer", pa.float64()),
        ("mid", pa.float64()),
        ("spread", pa.float64()),
        ("rel_spread", pa.float64()),
        ("volume", pa.int32()),
        ("open_interest", pa.int32()),
        ("last_date", pa.timestamp("ns")),
        ("forward_price", pa.float64()),
        ("log_moneyness", pa.float64()),
        ("impl_volatility", pa.float64()),
        ("delta", pa.float64()),
        ("gamma", pa.float64()),
        ("vega", pa.float64()),
        ("theta", pa.float64()),
        ("is_crossed", pa.bool_()),
        ("has_valid_quote", pa.bool_()),
    ]
)

OPTION_USECOLS = [
    "date",
    "symbol",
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
    "am_settlement",
    "expiry_indicator",
]


def clean_security_history(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["effect_date"] = pd.to_datetime(out["effect_date"])
    return out.sort_values(["secid", "effect_date"]).reset_index(drop=True)


def clean_spot_daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    keep = ["date", "open", "high", "low", "close", "return"]
    out = out[keep].copy()
    out["log_return"] = np.log(out["close"] / out["close"].shift(1))
    return out


def clean_dividend_yield(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    # Raw CSV is unsorted by date — sorting is mandatory before lags/diffs.
    out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    out["q"] = out["rate"] / 100.0
    out["is_zero_clamped"] = out["rate"] == 0.0
    return out[["date", "rate", "q", "is_zero_clamped"]]


def clean_zero_curve(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["days"] = out["days"].astype("int32")
    out = out.sort_values(["date", "days"]).drop_duplicates(
        subset=["date", "days"]
    ).reset_index(drop=True)
    out["r"] = out["rate"] / 100.0
    out["t_years"] = out["days"] / 365.0
    out["log_df"] = -out["r"] * out["t_years"]
    out["curve_regime"] = np.where(
        out["date"] < ZERO_CURVE_REGIME_BREAK, "pre_2021_12_08", "post_2021_12_08"
    )

    # Flag days where the entire curve is identical to the prior trading day.
    sig = (
        out.assign(_pair=out["days"].astype(str) + ":" + out["rate"].round(6).astype(str))
        .groupby("date", sort=True)["_pair"]
        .agg("|".join)
    )
    stale_dates = set(sig.index[sig == sig.shift(1)])
    out["is_stale_repeat"] = out["date"].isin(stale_dates)
    return out[
        ["date", "days", "rate", "r", "t_years", "log_df", "curve_regime", "is_stale_repeat"]
    ]


def clean_forward_curve(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.rename(
        columns={
            "expiration": "exdate",
            "AMSettlement": "am_settlement",
            "ForwardPrice": "forward_price",
        }
    )
    out["date"] = pd.to_datetime(out["date"])
    out["exdate"] = pd.to_datetime(out["exdate"])
    out["am_settlement"] = out["am_settlement"].astype("int8")
    out = out.sort_values(["date", "exdate", "am_settlement"]).reset_index(drop=True)

    dups = int(out.duplicated(subset=["date", "exdate", "am_settlement"]).sum())
    if dups > 0:
        raise ValueError(
            f"forward_curve has {dups} duplicate (date, exdate, am_settlement) keys."
        )

    n_am = out.groupby(["date", "exdate"])["am_settlement"].transform("nunique")
    out["has_both_am_pm"] = n_am > 1
    out["dte"] = (out["exdate"] - out["date"]).dt.days.astype("int32")
    return out[["date", "exdate", "dte", "am_settlement", "forward_price", "has_both_am_pm"]]


def clean_vol_surface_std(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["days"] = out["days"].astype("int32")
    out["delta"] = out["delta"].astype("int16")
    out = out.sort_values(["date", "days", "cp_flag", "delta"]).reset_index(drop=True)
    out["is_null_iv"] = out["impl_volatility"].isna()
    keep = [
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
    return out[keep]


def clean_option_quotes_chunk(
    chunk: pd.DataFrame,
    forward_curve: pd.DataFrame,
) -> pd.DataFrame:
    """Clean one chunk of Options_Prices.csv and attach exact OptionMetrics forwards."""
    out = chunk.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["exdate"] = pd.to_datetime(out["exdate"])
    out["last_date"] = pd.to_datetime(out["last_date"], errors="coerce")
    out["am_settlement"] = out["am_settlement"].astype("int8")
    out["optionid"] = out["optionid"].astype("int64")
    out["volume"] = out["volume"].astype("int32")
    out["open_interest"] = out["open_interest"].astype("int32")

    out["root"] = out["symbol"].str.split().str[0]
    out["expiry_indicator"] = out["expiry_indicator"].fillna("").astype(str)
    out["strike"] = out["strike_price"].astype("float64") / 1000.0
    out["dte"] = (out["exdate"] - out["date"]).dt.days.astype("int32")

    bid = out["best_bid"].astype("float64")
    ask = out["best_offer"].astype("float64")
    out["mid"] = 0.5 * (bid + ask)
    out["spread"] = ask - bid
    out["rel_spread"] = np.where(out["mid"] > 0, out["spread"] / out["mid"], np.nan)
    out["is_crossed"] = bid > ask
    out["has_valid_quote"] = (bid > 0) & (ask > bid) & out["impl_volatility"].notna()

    # Exact 3-column join prevents many-to-many collisions on AM/PM shared expiries.
    fwd = forward_curve[["date", "exdate", "am_settlement", "forward_price"]]
    out = out.merge(fwd, on=["date", "exdate", "am_settlement"], how="left")
    out["log_moneyness"] = np.where(
        (out["forward_price"] > 0) & (out["strike"] > 0),
        np.log(out["strike"] / out["forward_price"]),
        np.nan,
    )

    out["year"] = out["date"].dt.year.astype("int16")

    ordered_cols = [
        "date",
        "exdate",
        "dte",
        "optionid",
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
        "rel_spread",
        "volume",
        "open_interest",
        "last_date",
        "forward_price",
        "log_moneyness",
        "impl_volatility",
        "delta",
        "gamma",
        "vega",
        "theta",
        "is_crossed",
        "has_valid_quote",
        "year",
    ]
    return out[ordered_cols]


def write_option_quotes_parquet(
    forward_curve: pd.DataFrame,
    output_dir: Path | None = None,
    chunksize: int = 500_000,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Stream Options_Prices.csv into hive-partitioned year=YYYY Parquet files."""
    dest = output_dir or PROCESSED_FILES["option_quotes"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    stats = {
        "rows_total": 0,
        "rows_valid_quote": 0,
        "rows_crossed": 0,
        "rows_null_iv": 0,
        "rows_missing_forward": 0,
        "rows_zero_volume": 0,
        "rows_zero_oi": 0,
        "rows_am_settled": 0,
        "chunks_written": 0,
    }
    part_counters: dict[int, int] = {}

    for chunk in iter_raw_option_quotes(
        chunksize=chunksize, usecols=OPTION_USECOLS, nrows=max_rows
    ):
        cleaned = clean_option_quotes_chunk(chunk, forward_curve)
        stats["rows_total"] += len(cleaned)
        stats["rows_valid_quote"] += int(cleaned["has_valid_quote"].sum())
        stats["rows_crossed"] += int(cleaned["is_crossed"].sum())
        stats["rows_null_iv"] += int(cleaned["impl_volatility"].isna().sum())
        stats["rows_missing_forward"] += int(cleaned["forward_price"].isna().sum())
        stats["rows_zero_volume"] += int((cleaned["volume"] == 0).sum())
        stats["rows_zero_oi"] += int((cleaned["open_interest"] == 0).sum())
        stats["rows_am_settled"] += int((cleaned["am_settlement"] == 1).sum())

        for year, grp in cleaned.groupby("year", sort=True):
            y = int(year)
            part_dir = dest / f"year={y}"
            part_dir.mkdir(parents=True, exist_ok=True)
            idx = part_counters.get(y, 0)
            part_counters[y] = idx + 1
            table = pa.Table.from_pandas(
                grp.drop(columns=["year"]),
                schema=OPTION_QUOTES_SCHEMA,
                preserve_index=False,
            )
            pq.write_table(
                table,
                part_dir / f"part-{idx:04d}.parquet",
                compression="snappy",
            )
        stats["chunks_written"] += 1
        print(
            f"[option_quotes] chunk {stats['chunks_written']}: "
            f"{stats['rows_total']:,} rows processed",
            flush=True,
        )

    return stats


def build_all(
    include_options: bool = True,
    chunksize: int = 500_000,
    options_max_rows: int | None = None,
) -> dict[str, Any]:
    """Run the full cleaning & Parquet build pipeline and save an audit JSON."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

    sec_hist = clean_security_history(load_raw_security_history())
    spot = clean_spot_daily(load_raw_spot_daily())
    dy = clean_dividend_yield(load_raw_dividend_yield())
    zc = clean_zero_curve(load_raw_zero_curve())
    fwd = clean_forward_curve(load_raw_forward_curve())
    vs = clean_vol_surface_std(load_raw_vol_surface_std())

    small_tables = {
        "security_history": sec_hist,
        "spot_daily": spot,
        "dividend_yield": dy,
        "zero_curve": zc,
        "forward_curve": fwd,
        "vol_surface_std": vs,
    }
    summary: dict[str, Any] = {}
    for name, df in small_tables.items():
        path = PROCESSED_FILES[name]
        df.to_parquet(path, index=False, compression="snappy")
        summary[name] = {
            "rows": int(len(df)),
            "cols": list(df.columns),
            "path": str(path),
        }
        print(f"[{name}] wrote {len(df):,} rows -> {path.name}", flush=True)

    summary["checks"] = {
        "spot_dates": int(spot["date"].nunique()),
        "dividend_zero_clamped_rows": int(dy["is_zero_clamped"].sum()),
        "zero_curve_stale_repeat_days": int(
            zc.loc[zc["is_stale_repeat"], "date"].nunique()
        ),
        "zero_curve_pre_break_days": int(
            zc.loc[zc["curve_regime"] == "pre_2021_12_08", "date"].nunique()
        ),
        "zero_curve_post_break_days": int(
            zc.loc[zc["curve_regime"] == "post_2021_12_08", "date"].nunique()
        ),
        "forward_shared_am_pm_rows": int(fwd["has_both_am_pm"].sum()),
        "vol_surface_null_iv_rows": int(vs["is_null_iv"].sum()),
    }

    if include_options:
        summary["option_quotes"] = write_option_quotes_parquet(
            forward_curve=fwd,
            chunksize=chunksize,
            max_rows=options_max_rows,
        )

    audit_path = RESULTS_TABLES / "cleaning_summary.json"
    audit_path.write_text(json.dumps(summary, indent=2))
    print(f"[audit] wrote {audit_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean WRDS NDX data to Parquet.")
    parser.add_argument(
        "--skip-options",
        action="store_true",
        help="Only build the 6 reference/surface Parquet tables.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=500_000,
        help="Chunk size when streaming Options_Prices.csv.",
    )
    parser.add_argument(
        "--options-max-rows",
        type=int,
        default=None,
        help="Optional row cap for quick testing.",
    )
    args = parser.parse_args()
    build_all(
        include_options=not args.skip_options,
        chunksize=args.chunksize,
        options_max_rows=args.options_max_rows,
    )


if __name__ == "__main__":
    main()
