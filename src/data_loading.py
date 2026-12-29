"""Paths and loading utilities for raw CSV and processed Parquet datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd
import pyarrow.dataset as ds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_INTERMEDIATE = DATA_DIR / "intermediate"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_FIGURES = RESULTS_DIR / "figures"
RESULTS_TABLES = RESULTS_DIR / "tables"

RAW_FILES: dict[str, Path] = {
    "security_history": DATA_RAW / "Security_Name_History.csv",
    "spot_daily": DATA_RAW / "Security_Prices.csv",
    "dividend_yield": DATA_RAW / "Index_Dividend_Yield.csv",
    "zero_curve": DATA_RAW / "Zero_Coupon_Yield_curve.csv",
    "forward_curve": DATA_RAW / "Forward_Price.csv",
    "vol_surface_std": DATA_RAW / "Volatility_Surface.csv",
    "option_quotes": DATA_RAW / "Options_Prices.csv",
}

PROCESSED_FILES: dict[str, Path] = {
    "security_history": DATA_PROCESSED / "security_history.parquet",
    "spot_daily": DATA_PROCESSED / "spot_daily.parquet",
    "dividend_yield": DATA_PROCESSED / "dividend_yield.parquet",
    "zero_curve": DATA_PROCESSED / "zero_curve.parquet",
    "forward_curve": DATA_PROCESSED / "forward_curve.parquet",
    "vol_surface_std": DATA_PROCESSED / "vol_surface_std.parquet",
    "option_prices": DATA_PROCESSED / "option_prices.parquet",
    "ndx_daily_features": DATA_PROCESSED / "ndx_daily_features.parquet",
    "ndx_options_research": DATA_PROCESSED / "ndx_options_research.parquet",
}


def get_raw_file_summary() -> pd.DataFrame:
    """Return file existence and size metadata for all raw WRDS downloads."""
    rows = []
    for table, path in RAW_FILES.items():
        exists = path.exists()
        size_mb = path.stat().st_size / (1024**2) if exists else None
        rows.append(
            {
                "table": table,
                "filename": path.name,
                "is_symlink": path.is_symlink(),
                "exists": exists,
                "size_mb": round(size_mb, 3) if size_mb is not None else None,
            }
        )
    return pd.DataFrame(rows)


def load_raw_security_history() -> pd.DataFrame:
    return pd.read_csv(RAW_FILES["security_history"], parse_dates=["effect_date"])


def load_raw_spot_daily() -> pd.DataFrame:
    return pd.read_csv(RAW_FILES["spot_daily"], parse_dates=["date"])


def load_raw_dividend_yield() -> pd.DataFrame:
    return pd.read_csv(RAW_FILES["dividend_yield"], parse_dates=["date"])


def load_raw_zero_curve() -> pd.DataFrame:
    return pd.read_csv(RAW_FILES["zero_curve"], parse_dates=["date"])


def load_raw_forward_curve() -> pd.DataFrame:
    return pd.read_csv(
        RAW_FILES["forward_curve"], parse_dates=["date", "expiration"]
    )


def load_raw_vol_surface_std() -> pd.DataFrame:
    return pd.read_csv(RAW_FILES["vol_surface_std"], parse_dates=["date"])


def iter_raw_option_quotes(
    chunksize: int = 500_000,
    usecols: Optional[list[str]] = None,
    nrows: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    """Stream Options_Prices.csv in memory-safe chunks."""
    reader = pd.read_csv(
        RAW_FILES["option_quotes"],
        chunksize=chunksize,
        usecols=usecols,
        nrows=nrows,
        low_memory=False,
    )
    yield from reader


def load_processed(table: str) -> pd.DataFrame:
    """Load a single-file processed Parquet table (excludes option_quotes)."""
    if table == "option_quotes":
        raise ValueError(
            "Use load_option_quotes() with date/year/column filters for the "
            "20.7M-row option_quotes dataset."
        )
    path = PROCESSED_FILES[table]
    if not path.exists():
        raise FileNotFoundError(
            f"Processed table not found at {path}. Run `python -m src.data_cleaning` first."
        )
    return pd.read_parquet(path)


def load_option_prices(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[list[str]] = None,
    am_settlement: Optional[int] = None,
    clean_only: bool = False,
) -> pd.DataFrame:
    """Load filtered slices of data/processed/option_prices.parquet using predicate pushdown."""
    path = PROCESSED_FILES["option_prices"]
    if not path.exists():
        raise FileNotFoundError(
            f"option_prices.parquet not found at {path}. "
            "Run `python -m src.build_option_prices` first."
        )
    dataset = ds.dataset(path, format="parquet")
    filters = []
    if start_date is not None:
        filters.append(ds.field("date") >= pd.Timestamp(start_date))
    if end_date is not None:
        filters.append(ds.field("date") <= pd.Timestamp(end_date))
    if am_settlement is not None:
        filters.append(ds.field("am_settlement") == int(am_settlement))
    if clean_only:
        filters.append(ds.field("flag_any_quality_issue") == False)  # noqa: E712

    combined_filter = None
    for f in filters:
        combined_filter = f if combined_filter is None else (combined_filter & f)

    return dataset.to_table(columns=columns, filter=combined_filter).to_pandas()


def load_daily_features() -> pd.DataFrame:
    """Load the Phase 6 daily market, curve, volatility, liquidity, and regime table."""
    path = PROCESSED_FILES["ndx_daily_features"]
    if not path.exists():
        raise FileNotFoundError(
            f"ndx_daily_features.parquet not found at {path}. "
            "Run `python -m src.build_integrated` first."
        )
    return pd.read_parquet(path)


def load_research_dataset(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[list[str]] = None,
    am_settlement: Optional[int] = None,
    clean_only: bool = False,
    vol_regime: Optional[str] = None,
) -> pd.DataFrame:
    """Load filtered slices of data/processed/ndx_options_research.parquet."""
    path = PROCESSED_FILES["ndx_options_research"]
    if not path.exists():
        raise FileNotFoundError(
            f"ndx_options_research.parquet not found at {path}. "
            "Run `python -m src.build_integrated` first."
        )
    dataset = ds.dataset(path, format="parquet")
    filters = []
    if start_date is not None:
        filters.append(ds.field("date") >= pd.Timestamp(start_date))
    if end_date is not None:
        filters.append(ds.field("date") <= pd.Timestamp(end_date))
    if am_settlement is not None:
        filters.append(ds.field("am_settlement") == int(am_settlement))
    if clean_only:
        filters.append(ds.field("flag_any_quality_issue") == False)  # noqa: E712
    if vol_regime is not None:
        filters.append(ds.field("vol_regime_trailing") == vol_regime)

    combined_filter = None
    for f in filters:
        combined_filter = f if combined_filter is None else (combined_filter & f)

    return dataset.to_table(columns=columns, filter=combined_filter).to_pandas()


def load_option_quotes(
    years: Optional[Iterable[int]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[list[str]] = None,
    am_settlement: Optional[int] = None,
    valid_quotes_only: bool = False,
) -> pd.DataFrame:
    """Load filtered slices of the year-partitioned option_quotes Parquet dataset."""
    path = PROCESSED_FILES["option_quotes"]
    if not path.exists():
        raise FileNotFoundError(
            f"Processed option_quotes dataset not found at {path}. "
            "Run `python -m src.data_cleaning` first."
        )
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    filters = []
    if years is not None:
        filters.append(ds.field("year").isin([int(y) for y in years]))
    if start_date is not None:
        filters.append(ds.field("date") >= pd.Timestamp(start_date))
    if end_date is not None:
        filters.append(ds.field("date") <= pd.Timestamp(end_date))
    if am_settlement is not None:
        filters.append(ds.field("am_settlement") == int(am_settlement))
    if valid_quotes_only:
        filters.append(ds.field("has_valid_quote") == True)  # noqa: E712

    combined_filter = None
    for f in filters:
        combined_filter = f if combined_filter is None else (combined_filter & f)

    table = dataset.to_table(columns=columns, filter=combined_filter)
    return table.to_pandas()
