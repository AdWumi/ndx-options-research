"""Phase 7 — Full-file Exploratory Data Analysis across all 20,679,242 NDX/NDXP rows.

Streams data/processed/ndx_options_research.parquet row-group by row-group (zero sampling),
keeping AM-settled (NDX, am_settlement=1) and PM-settled (NDXP, am_settlement=0) strictly
distinguishable throughout.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sp_stats

from src.data_loading import PROCESSED_FILES, RESULTS_TABLES

DTE_BINS = [-1, 0, 7, 30, 60, 90, 180, 365, 10000]
DTE_LABELS = ["0DTE", "1-7d", "8-30d", "31-60d", "61-90d", "91-180d", "181-365d", ">365d"]

MON_BINS = [-100.0, -0.20, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.20, 100.0]
MON_LABELS = [
    "<-0.20",
    "[-0.20,-0.10)",
    "[-0.10,-0.05)",
    "[-0.05,-0.02)",
    "[-0.02,0.02]",
    "(0.02,0.05]",
    "(0.05,0.10]",
    "(0.10,0.20]",
    ">0.20",
]

IV_HIST_EDGES = np.linspace(0.0, 1.5, 151)  # 1% bins from 0% to 150%
SPREAD_HIST_EDGES = np.linspace(0.0, 0.50, 101)  # 0.5% bins from 0% to 50%

READ_COLS = [
    "date",
    "am_settlement",
    "root",
    "cp_flag",
    "dte",
    "strike",
    "log_moneyness",
    "volume",
    "open_interest",
    "dollar_volume",
    "dollar_oi",
    "mid",
    "spread",
    "rel_spread",
    "spread_bps_spot",
    "impl_volatility",
    "is_otm",
    "flag_any_quality_issue",
]


def _dist_stats_from_hist(counts: np.ndarray, edges: np.ndarray, total_n: int, s1: float, s2: float, s3: float, s4: float, mn: float, mx: float) -> dict[str, Any]:
    if total_n == 0:
        return {"n": 0}
    mean = s1 / total_n
    var = max(s2 / total_n - mean**2, 0.0)
    std = float(np.sqrt(var))
    if std > 0:
        m3 = s3 / total_n - 3 * mean * (s2 / total_n) + 2 * mean**3
        m4 = (
            s4 / total_n
            - 4 * mean * (s3 / total_n)
            + 6 * mean**2 * (s2 / total_n)
            - 3 * mean**4
        )
        skew = float(m3 / std**3)
        excess_kurt = float(m4 / std**4 - 3.0)
    else:
        skew = 0.0
        excess_kurt = 0.0

    cdf = np.cumsum(counts) / np.maximum(counts.sum(), 1)
    mids = 0.5 * (edges[:-1] + edges[1:])

    def _q(p: float) -> float:
        idx = int(np.searchsorted(cdf, p))
        return float(mids[min(idx, len(mids) - 1)])

    return {
        "n": int(total_n),
        "min": round(mn, 5),
        "p01": round(_q(0.01), 5),
        "p05": round(_q(0.05), 5),
        "p25": round(_q(0.25), 5),
        "median": round(_q(0.50), 5),
        "mean": round(mean, 5),
        "std": round(std, 5),
        "p75": round(_q(0.75), 5),
        "p95": round(_q(0.95), 5),
        "p99": round(_q(0.99), 5),
        "max": round(mx, 5),
        "skew": round(skew, 3),
        "excess_kurtosis": round(excess_kurt, 3),
    }


def run_phase7_eda() -> dict[str, Any]:
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(PROCESSED_FILES["ndx_options_research"])

    ysc_parts = []
    dte_parts = []
    mon_parts = []
    spd_parts = []
    monthly_parts = []
    strike_year_parts = []

    # Streaming exact moment + fine-bin histogram accumulators for IV (clean quotes)
    iv_acc: dict[str, dict[str, Any]] = {}
    def _init_acc() -> dict[str, Any]:
        return {
            "counts": np.zeros(len(IV_HIST_EDGES) - 1, dtype=np.int64),
            "n": 0, "s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 0.0,
            "mn": float("inf"), "mx": float("-inf"),
        }

    def _update_acc(key: str, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        a = iv_acc.setdefault(key, _init_acc())
        h, _ = np.histogram(np.clip(arr, IV_HIST_EDGES[0], IV_HIST_EDGES[-1] - 1e-12), bins=IV_HIST_EDGES)
        a["counts"] += h
        a["n"] += len(arr)
        a["s1"] += float(arr.sum())
        sq = arr * arr
        a["s2"] += float(sq.sum())
        a["s3"] += float((sq * arr).sum())
        a["s4"] += float((sq * sq).sum())
        a["mn"] = min(a["mn"], float(arr.min()))
        a["mx"] = max(a["mx"], float(arr.max()))

    spread_hist_am = np.zeros(len(SPREAD_HIST_EDGES) - 1, dtype=np.int64)
    spread_hist_pm = np.zeros(len(SPREAD_HIST_EDGES) - 1, dtype=np.int64)
    iv_hist_by_year: dict[int, np.ndarray] = {}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=READ_COLS).to_pandas()
        year = df["date"].dt.year.to_numpy()
        month = df["date"].dt.to_period("M").astype(str).to_numpy()
        is_clean = (~df["flag_any_quality_issue"]).to_numpy()
        is_am = (df["am_settlement"] == 1).to_numpy()
        is_otm = df["is_otm"].to_numpy()
        vol = df["volume"].to_numpy()
        oi = df["open_interest"].to_numpy()
        dvol = df["dollar_volume"].to_numpy()
        doi = df["dollar_oi"].to_numpy()
        mid = df["mid"].to_numpy()
        spd = df["spread"].to_numpy()
        rspd = df["rel_spread"].to_numpy()
        iv = df["impl_volatility"].to_numpy()

        dte_cat = pd.cut(df["dte"], bins=DTE_BINS, labels=DTE_LABELS, ordered=True)
        mon_cat = pd.cut(df["log_moneyness"], bins=MON_BINS, labels=MON_LABELS, ordered=True)

        tmp = pd.DataFrame(
            {
                "year": year,
                "month": month,
                "date": df["date"].to_numpy(),
                "am_settlement": df["am_settlement"].to_numpy(),
                "cp_flag": df["cp_flag"].to_numpy(),
                "dte_bucket": dte_cat,
                "mon_bucket": mon_cat,
                "strike": df["strike"].to_numpy(),
                "rows": 1,
                "rows_clean": is_clean.astype(np.int64),
                "rows_with_vol": (vol > 0).astype(np.int64),
                "rows_with_oi": (oi > 0).astype(np.int64),
                "volume": vol,
                "open_interest": oi,
                "dollar_volume": dvol,
                "dollar_oi": doi,
                "otm_volume": np.where(is_otm, vol, 0),
                "otm_oi": np.where(is_otm, oi, 0),
                "vol_0dte": np.where(df["dte"].to_numpy() == 0, vol, 0),
                "vol_1_7d": np.where((df["dte"].to_numpy() >= 1) & (df["dte"].to_numpy() <= 7), vol, 0),
                "spd_clean_sum": np.where(is_clean, spd, 0.0),
                "rspd_clean_sum": np.where(is_clean & np.isfinite(rspd), rspd, 0.0),
                "rspd_clean_n": (is_clean & np.isfinite(rspd)).astype(np.int64),
                "iv_clean_sum": np.where(is_clean & np.isfinite(iv), iv, 0.0),
                "iv_clean_n": (is_clean & np.isfinite(iv)).astype(np.int64),
                "vol_weighted_rspd_sum": np.where(is_clean & np.isfinite(rspd), rspd * vol, 0.0),
                "vol_clean_sum": np.where(is_clean & np.isfinite(rspd), vol, 0),
            }
        )

        # 1. Year × Settlement × Call/Put
        ysc_parts.append(
            tmp.groupby(["year", "am_settlement", "cp_flag"], sort=True)[
                ["rows", "rows_clean", "rows_with_vol", "rows_with_oi", "volume", "open_interest",
                 "dollar_volume", "dollar_oi", "otm_volume", "otm_oi",
                 "spd_clean_sum", "rspd_clean_sum", "rspd_clean_n", "iv_clean_sum", "iv_clean_n",
                 "vol_weighted_rspd_sum", "vol_clean_sum"]
            ].sum().reset_index()
        )

        # 2. DTE bucket × Settlement
        dte_parts.append(
            tmp.groupby(["am_settlement", "dte_bucket"], observed=False)[
                ["rows", "rows_clean", "rows_with_vol", "volume", "open_interest", "dollar_volume",
                 "spd_clean_sum", "rspd_clean_sum", "rspd_clean_n", "iv_clean_sum", "iv_clean_n",
                 "vol_weighted_rspd_sum", "vol_clean_sum"]
            ].sum().reset_index()
        )

        # 3. Moneyness bucket × Settlement × Call/Put
        mon_parts.append(
            tmp.groupby(["am_settlement", "cp_flag", "mon_bucket"], observed=False)[
                ["rows", "rows_clean", "volume", "open_interest", "dollar_volume",
                 "rspd_clean_sum", "rspd_clean_n", "iv_clean_sum", "iv_clean_n"]
            ].sum().reset_index()
        )

        # 4. Spread matrix: Year × DTE bucket × Settlement
        spd_parts.append(
            tmp.groupby(["year", "am_settlement", "dte_bucket"], observed=False)[
                ["rows_clean", "spd_clean_sum", "rspd_clean_sum", "rspd_clean_n", "vol_weighted_rspd_sum", "vol_clean_sum"]
            ].sum().reset_index()
        )

        # 5. Monthly market activity × Settlement
        monthly_parts.append(
            tmp.groupby(["month", "am_settlement"], sort=True)[
                ["rows", "rows_clean", "volume", "open_interest", "dollar_volume", "vol_0dte", "vol_1_7d",
                 "rspd_clean_sum", "rspd_clean_n", "vol_weighted_rspd_sum", "vol_clean_sum"]
            ].sum().reset_index()
        )

        # 6. Strike summary by year & settlement
        strike_year_parts.append(
            tmp.groupby(["year", "am_settlement"], sort=True)["strike"]
            .agg(["min", "max"])
            .reset_index()
        )

        # 7. Exact IV moments & histograms (clean quotes only)
        iv_ok = is_clean & np.isfinite(iv)
        _update_acc("all_clean", iv[iv_ok])
        _update_acc("am_clean", iv[iv_ok & is_am])
        _update_acc("pm_clean", iv[iv_ok & (~is_am)])
        _update_acc("call_clean", iv[iv_ok & (df["cp_flag"].to_numpy() == "C")])
        _update_acc("put_clean", iv[iv_ok & (df["cp_flag"].to_numpy() == "P")])
        for y in np.unique(year):
            yi = int(y)
            sub_iv = iv[iv_ok & (year == y)]
            _update_acc(f"year_{yi}", sub_iv)
            hy, _ = np.histogram(np.clip(sub_iv, IV_HIST_EDGES[0], IV_HIST_EDGES[-1] - 1e-12), bins=IV_HIST_EDGES)
            iv_hist_by_year[yi] = iv_hist_by_year.get(yi, np.zeros(len(IV_HIST_EDGES) - 1, dtype=np.int64)) + hy

        # Spread histograms (clean, valid finite rel_spread)
        rs_ok = is_clean & np.isfinite(rspd) & (rspd >= 0)
        ha, _ = np.histogram(np.clip(rspd[rs_ok & is_am], 0, SPREAD_HIST_EDGES[-1] - 1e-12), bins=SPREAD_HIST_EDGES)
        hp, _ = np.histogram(np.clip(rspd[rs_ok & (~is_am)], 0, SPREAD_HIST_EDGES[-1] - 1e-12), bins=SPREAD_HIST_EDGES)
        spread_hist_am += ha
        spread_hist_pm += hp

        if (rg + 1) % 10 == 0 or rg + 1 == pf.num_row_groups:
            print(f"[phase7] processed row group {rg+1}/{pf.num_row_groups}", flush=True)

    # Aggregate & add ratio columns
    ysc = pd.concat(ysc_parts, ignore_index=True).groupby(["year", "am_settlement", "cp_flag"], as_index=False).sum()
    ysc["settlement"] = np.where(ysc["am_settlement"] == 1, "AM_NDX", "PM_NDXP")
    ysc["mean_spread_pts"] = ysc["spd_clean_sum"] / np.maximum(ysc["rspd_clean_n"], 1)
    ysc["mean_rel_spread"] = ysc["rspd_clean_sum"] / np.maximum(ysc["rspd_clean_n"], 1)
    ysc["vw_rel_spread"] = ysc["vol_weighted_rspd_sum"] / np.maximum(ysc["vol_clean_sum"], 1)
    ysc["mean_iv_clean"] = ysc["iv_clean_sum"] / np.maximum(ysc["iv_clean_n"], 1)
    ysc["pct_rows_with_vol"] = 100.0 * ysc["rows_with_vol"] / ysc["rows"]
    ysc["otm_vol_share"] = ysc["otm_volume"] / np.maximum(ysc["volume"], 1)
    ysc.to_csv(RESULTS_TABLES / "phase7_by_year_settlement_cp.csv", index=False)

    dte_tab = pd.concat(dte_parts, ignore_index=True).groupby(["am_settlement", "dte_bucket"], observed=False, as_index=False).sum()
    dte_tab["settlement"] = np.where(dte_tab["am_settlement"] == 1, "AM_NDX", "PM_NDXP")
    dte_tab["mean_spread_pts"] = dte_tab["spd_clean_sum"] / np.maximum(dte_tab["rspd_clean_n"], 1)
    dte_tab["mean_rel_spread"] = dte_tab["rspd_clean_sum"] / np.maximum(dte_tab["rspd_clean_n"], 1)
    dte_tab["vw_rel_spread"] = dte_tab["vol_weighted_rspd_sum"] / np.maximum(dte_tab["vol_clean_sum"], 1)
    dte_tab["mean_iv_clean"] = dte_tab["iv_clean_sum"] / np.maximum(dte_tab["iv_clean_n"], 1)
    dte_tab["vol_share_within_settl"] = dte_tab["volume"] / dte_tab.groupby("am_settlement")["volume"].transform("sum")
    dte_tab["oi_share_within_settl"] = dte_tab["open_interest"] / dte_tab.groupby("am_settlement")["open_interest"].transform("sum")
    dte_tab.to_csv(RESULTS_TABLES / "phase7_dte_buckets.csv", index=False)

    mon_tab = pd.concat(mon_parts, ignore_index=True).groupby(["am_settlement", "cp_flag", "mon_bucket"], observed=False, as_index=False).sum()
    mon_tab["settlement"] = np.where(mon_tab["am_settlement"] == 1, "AM_NDX", "PM_NDXP")
    mon_tab["mean_rel_spread"] = mon_tab["rspd_clean_sum"] / np.maximum(mon_tab["rspd_clean_n"], 1)
    mon_tab["mean_iv_clean"] = mon_tab["iv_clean_sum"] / np.maximum(mon_tab["iv_clean_n"], 1)
    mon_tab.to_csv(RESULTS_TABLES / "phase7_moneyness_buckets.csv", index=False)

    spd_tab = pd.concat(spd_parts, ignore_index=True).groupby(["year", "am_settlement", "dte_bucket"], observed=False, as_index=False).sum()
    spd_tab["settlement"] = np.where(spd_tab["am_settlement"] == 1, "AM_NDX", "PM_NDXP")
    spd_tab["mean_spread_pts"] = spd_tab["spd_clean_sum"] / np.maximum(spd_tab["rspd_clean_n"], 1)
    spd_tab["mean_rel_spread"] = spd_tab["rspd_clean_sum"] / np.maximum(spd_tab["rspd_clean_n"], 1)
    spd_tab["vw_rel_spread"] = spd_tab["vol_weighted_rspd_sum"] / np.maximum(spd_tab["vol_clean_sum"], 1)
    spd_tab.to_csv(RESULTS_TABLES / "phase7_spread_matrix.csv", index=False)

    mon_act = pd.concat(monthly_parts, ignore_index=True).groupby(["month", "am_settlement"], as_index=False).sum()
    mon_act["settlement"] = np.where(mon_act["am_settlement"] == 1, "AM_NDX", "PM_NDXP")
    mon_act["mean_rel_spread"] = mon_act["rspd_clean_sum"] / np.maximum(mon_act["rspd_clean_n"], 1)
    mon_act["vw_rel_spread"] = mon_act["vol_weighted_rspd_sum"] / np.maximum(mon_act["vol_clean_sum"], 1)
    mon_act["share_0dte_vol"] = mon_act["vol_0dte"] / np.maximum(mon_act["volume"], 1)
    mon_act["share_1_7d_vol"] = mon_act["vol_1_7d"] / np.maximum(mon_act["volume"], 1)
    mon_act.to_csv(RESULTS_TABLES / "phase7_monthly_activity.csv", index=False)

    iv_stats_rows = []
    for k, a in iv_acc.items():
        st = _dist_stats_from_hist(
            a["counts"], IV_HIST_EDGES, a["n"], a["s1"], a["s2"], a["s3"], a["s4"], a["mn"], a["mx"]
        )
        st["segment"] = k
        iv_stats_rows.append(st)
    iv_stats_df = pd.DataFrame(iv_stats_rows)
    iv_stats_df.to_csv(RESULTS_TABLES / "phase7_iv_stats.csv", index=False)

    # Save histogram arrays for plotting in notebook 05
    np.savez_compressed(
        RESULTS_TABLES / "phase7_histograms.npz",
        iv_edges=IV_HIST_EDGES,
        spread_edges=SPREAD_HIST_EDGES,
        spread_am=spread_hist_am,
        spread_pm=spread_hist_pm,
        **{f"iv_year_{y}": h for y, h in iv_hist_by_year.items()},
    )

    strike_yr = (
        pd.concat(strike_year_parts, ignore_index=True)
        .groupby(["year", "am_settlement"], as_index=False)
        .agg(strike_min=("min", "min"), strike_max=("max", "max"))
    )

    # High-level call/put & AM/PM totals
    tot = ysc.groupby("settlement")[["rows", "volume", "open_interest", "dollar_volume"]].sum()
    cp_tot = ysc.groupby(["settlement", "cp_flag"])[["volume", "open_interest", "dollar_volume", "rows"]].sum()
    pc_vol_all = float(ysc[ysc["cp_flag"] == "P"]["volume"].sum() / ysc[ysc["cp_flag"] == "C"]["volume"].sum())
    pc_oi_all = float(ysc[ysc["cp_flag"] == "P"]["open_interest"].sum() / ysc[ysc["cp_flag"] == "C"]["open_interest"].sum())

    summary = {
        "total_rows": int(ysc["rows"].sum()),
        "total_volume": int(ysc["volume"].sum()),
        "total_dollar_volume_usd": round(float(ysc["dollar_volume"].sum()), 2),
        "put_call_volume_ratio_all": round(pc_vol_all, 4),
        "put_call_oi_ratio_all": round(pc_oi_all, 4),
        "by_settlement": tot.to_dict(orient="index"),
        "by_settlement_cp": {
            f"{idx[0]}_{idx[1]}": row.to_dict() for idx, row in cp_tot.iterrows()
        },
        "yearly_volume_am_pm": (
            ysc.groupby(["year", "settlement"])["volume"].sum().unstack().to_dict(orient="index")
        ),
        "yearly_pm_vol_share_pct": (
            (100.0 * ysc[ysc["am_settlement"] == 0].groupby("year")["volume"].sum()
             / ysc.groupby("year")["volume"].sum()).round(2).to_dict()
        ),
        "strike_ranges_by_year": strike_yr.to_dict(orient="records"),
        "iv_all_clean": iv_stats_df[iv_stats_df["segment"] == "all_clean"].iloc[0].to_dict(),
        "iv_am_clean": iv_stats_df[iv_stats_df["segment"] == "am_clean"].iloc[0].to_dict(),
        "iv_pm_clean": iv_stats_df[iv_stats_df["segment"] == "pm_clean"].iloc[0].to_dict(),
    }
    (RESULTS_TABLES / "phase7_summary.json").write_text(json.dumps(summary, indent=2))
    print("[saved] phase7 tables and phase7_summary.json", flush=True)
    return summary


if __name__ == "__main__":
    run_phase7_eda()
