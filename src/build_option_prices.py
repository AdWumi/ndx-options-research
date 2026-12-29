"""Build data/processed/option_prices.parquet preserving ALL original WRDS variables
alongside standardized variables and 7 non-destructive data-quality flags.

Data-quality flags (no rows are deleted):
  1. flag_neg_bid_or_offer   : best_bid < 0 or best_offer < 0
  2. flag_ask_le_bid         : best_offer <= best_bid (crossed or locked)
  3. flag_zero_bid           : best_bid == 0
  4. flag_missing_iv         : impl_volatility is null
  5. flag_neg_volume_or_oi   : volume < 0 or open_interest < 0
  6. flag_exdate_before_date : exdate < date
  7. flag_dup_option_date    : duplicate (date, optionid) across full file
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_loading import (
    DATA_PROCESSED,
    RESULTS_TABLES,
    iter_raw_option_quotes,
    load_processed,
)

OUTPUT_PATH = DATA_PROCESSED / "option_prices.parquet"

OPTION_PRICES_SCHEMA = pa.schema(
    [
        # Original WRDS columns (all 27 retained, typed)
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
        ("forward_price", pa.float64()),       # original WRDS column (retained untouched)
        ("expiry_indicator", pa.string()),
        ("index_flag", pa.int8()),
        ("issuer", pa.string()),
        ("exercise_style", pa.string()),
        ("am_set_flag", pa.string()),          # original WRDS column (retained untouched)
        # Standardized & joined variables
        ("strike", pa.float64()),              # strike_price / 1000.0
        ("option_type", pa.string()),          # 'call' / 'put'
        ("root", pa.string()),                 # 'NDX' / 'NDXP'
        ("dte", pa.int32()),                   # (exdate - date).days
        ("mid", pa.float64()),                 # 0.5 * (best_bid + best_offer)
        ("spread", pa.float64()),              # best_offer - best_bid
        ("rel_spread", pa.float64()),          # spread / mid when mid > 0
        ("forward_price_om", pa.float64()),    # joined from Forward_Price.csv on (date, exdate, am_settlement)
        ("log_moneyness", pa.float64()),       # ln(strike / forward_price_om)
        # Step 2 data-quality flags (non-destructive)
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

ORDERED_COLS = [field.name for field in OPTION_PRICES_SCHEMA]


def _dup_flags_for_chunk(
    d_str: pd.Series,
    optionids: np.ndarray,
    seen_by_date: dict[str, set[int]],
) -> np.ndarray:
    """Compute exact per-row duplicate (date, optionid) flags across chunk boundaries."""
    active_dates = set(d_str.unique())
    for old_d in [k for k in seen_by_date if k not in active_dates]:
        del seen_by_date[old_d]

    flags = np.zeros(len(optionids), dtype=bool)
    dates_arr = d_str.to_numpy()
    for i in range(len(optionids)):
        dv = dates_arr[i]
        oid = int(optionids[i])
        seen = seen_by_date.setdefault(dv, set())
        if oid in seen:
            flags[i] = True
        else:
            seen.add(oid)
    return flags


def build_option_prices_parquet(chunksize: int = 500_000) -> dict[str, Any]:
    """Stream Options_Prices.csv into a single standardized option_prices.parquet file."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

    fwd = load_processed("forward_curve")[
        ["date", "exdate", "am_settlement", "forward_price"]
    ].rename(columns={"forward_price": "forward_price_om"})

    tmp_path = OUTPUT_PATH.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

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
        "forward_price_om_nulls": 0,
        "chunks_written": 0,
    }
    strike_scale_check = {"min_raw": float("inf"), "max_raw": float("-inf")}
    iv_check = {"min": float("inf"), "max": float("-inf")}

    try:
        for chunk in iter_raw_option_quotes(chunksize=chunksize):
            df = chunk.copy()

            # Preserve date string for fast exact PK tracking before datetime conversion
            d_str = df["date"].astype(str)

            # Original columns typed safely
            df["secid"] = df["secid"].astype("int32")
            df["date"] = pd.to_datetime(df["date"])
            df["exdate"] = pd.to_datetime(df["exdate"])
            df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
            df["symbol"] = df["symbol"].astype(str)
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
            df["root"] = df["symbol"].str.split().str[0]
            df["dte"] = (df["exdate"] - df["date"]).dt.days.astype("int32")
            df["mid"] = 0.5 * (df["best_bid"] + df["best_offer"])
            df["spread"] = df["best_offer"] - df["best_bid"]
            df["rel_spread"] = np.where(df["mid"] > 0, df["spread"] / df["mid"], np.nan)

            # Exact 3-column join for OptionMetrics forward price
            df = df.merge(fwd, on=["date", "exdate", "am_settlement"], how="left")
            df["log_moneyness"] = np.where(
                (df["forward_price_om"] > 0) & (df["strike"] > 0),
                np.log(df["strike"] / df["forward_price_om"]),
                np.nan,
            )

            # Step 2 data-quality flags (non-destructive)
            df["flag_neg_bid_or_offer"] = (df["best_bid"] < 0) | (df["best_offer"] < 0)
            df["flag_ask_le_bid"] = df["best_offer"] <= df["best_bid"]
            df["flag_zero_bid"] = df["best_bid"] == 0
            df["flag_missing_iv"] = df["impl_volatility"].isna()
            df["flag_neg_volume_or_oi"] = (df["volume"] < 0) | (df["open_interest"] < 0)
            df["flag_exdate_before_date"] = df["exdate"] < df["date"]
            df["flag_dup_option_date"] = _dup_flags_for_chunk(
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

            # Accumulate audit stats
            n = len(df)
            stats["rows_total"] += n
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
            ):
                stats[col] += int(df[col].sum())

            strike_scale_check["min_raw"] = min(
                strike_scale_check["min_raw"], float(df["strike_price"].min())
            )
            strike_scale_check["max_raw"] = max(
                strike_scale_check["max_raw"], float(df["strike_price"].max())
            )
            iv_valid = df["impl_volatility"].dropna()
            if not iv_valid.empty:
                iv_check["min"] = min(iv_check["min"], float(iv_valid.min()))
                iv_check["max"] = max(iv_check["max"], float(iv_valid.max()))

            table = pa.Table.from_pandas(
                df[ORDERED_COLS],
                schema=OPTION_PRICES_SCHEMA,
                preserve_index=False,
            )
            if writer is None:
                writer = pq.ParquetWriter(
                    tmp_path, OPTION_PRICES_SCHEMA, compression="snappy"
                )
            writer.write_table(table)
            stats["chunks_written"] += 1
            print(
                f"[option_prices.parquet] chunk {stats['chunks_written']}: "
                f"{stats['rows_total']:,} rows written",
                flush=True,
            )
    finally:
        if writer is not None:
            writer.close()

    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()
    tmp_path.replace(OUTPUT_PATH)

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
    ):
        cnt = stats[col]
        flag_rows.append(
            {
                "flag": col,
                "count": cnt,
                "pct_of_total": round(100.0 * cnt / total, 5) if total else 0.0,
            }
        )

    size_mb = OUTPUT_PATH.stat().st_size / (1024**2)
    report = {
        "output_path": str(OUTPUT_PATH),
        "file_size_mb": round(size_mb, 2),
        "columns": ORDERED_COLS,
        "num_columns": len(ORDERED_COLS),
        "strike_scale_check": strike_scale_check,
        "iv_range_check": iv_check,
        "stats": stats,
        "flag_summary": flag_rows,
    }
    out_json = RESULTS_TABLES / "option_prices_quality_flags.json"
    out_csv = RESULTS_TABLES / "option_prices_quality_flags.csv"
    out_json.write_text(json.dumps(report, indent=2))
    pd.DataFrame(flag_rows).to_csv(out_csv, index=False)
    print(f"[saved] {OUTPUT_PATH} ({size_mb:.1f} MB)", flush=True)
    print(f"[saved] {out_json}", flush=True)
    print(f"[saved] {out_csv}", flush=True)
    return report


def main() -> None:
    build_option_prices_parquet()


if __name__ == "__main__":
    main()
