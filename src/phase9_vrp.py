"""Phase 9 — Volatility & Variance Risk Premium (VRP) Analysis.

Computes exact horizon-matched IV vs forward realized volatility/variance across
6 maturities (10, 30, 60, 91, 182, 365 calendar days → 7, 21, 41, 63, 126, 252 trading days),
plus 30-day model-free implied variance (VIX-style discrete strike integral, AM vs PM separated)
directly from clean OTM option quotes in ndx_options_research.parquet.

Uses Newey-West HAC standard errors for all overlapping-horizon t-stats and regressions,
alongside non-overlapping robustness checks.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.data_loading import PROCESSED_FILES, RESULTS_TABLES, load_daily_features

MATURITY_MAP = [
    (10, 7),
    (30, 21),
    (60, 41),
    (91, 63),
    (182, 126),
    (365, 252),
]


def _hac_mean_test(series: pd.Series, maxlags: int) -> dict[str, Any]:
    s = series.dropna().to_numpy(dtype=float)
    if len(s) < 10:
        return {"n": int(len(s))}
    res = sm.OLS(s, np.ones((len(s), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "n": int(len(s)),
        "mean": float(s.mean()),
        "median": float(np.median(s)),
        "std": float(s.std(ddof=1)),
        "pct_positive": float(100.0 * np.mean(s > 0)),
        "hac_se": float(res.bse[0]),
        "hac_t": float(res.tvalues[0]),
        "hac_p": float(res.pvalues[0]),
    }


def _compute_forward_rv(log_ret: np.ndarray, h: int, zero_mean: bool = True) -> np.ndarray:
    """Exact forward realized volatility over days t+1 .. t+h (annualized)."""
    n = len(log_ret)
    out = np.full(n, np.nan, dtype=float)
    for t in range(n - h):
        win = log_ret[t + 1 : t + h + 1]
        if np.any(np.isnan(win)):
            continue
        if zero_mean:
            var_ann = (252.0 / h) * float(np.sum(win**2))
        else:
            var_ann = 252.0 * float(np.var(win, ddof=1))
        out[t] = np.sqrt(max(var_ann, 0.0))
    return out


def _compute_model_free_iv_30d() -> pd.DataFrame:
    """Compute CBOE VIX-style model-free 30d implied volatility from clean OTM quotes,
    separating AM-settled (NDX) and PM-settled (NDXP) contracts.

    Formula per expiry slice:
        sigma^2 = (2 / T) * sum(dK_i / K_i^2 * exp(r*T) * Q_i) - (1 / T) * (F / K0 - 1)^2
    """
    pf = pq.ParquetFile(PROCESSED_FILES["ndx_options_research"])
    cols = [
        "date", "exdate", "dte", "t_years", "am_settlement", "cp_flag",
        "strike", "mid", "forward_price_om", "r_interp", "is_otm",
        "flag_any_quality_issue", "rel_spread",
    ]
    rows = []
    carry: pd.DataFrame | None = None

    def _process_group_df(block: pd.DataFrame) -> None:
        for (dt, am_val), g in block.groupby(["date", "am_settlement"]):
            exd_tbl = g[["exdate", "dte"]].drop_duplicates()
            exd = exd_tbl.loc[(exd_tbl["dte"] - 30).abs().idxmin(), "exdate"]
            slc = g[g["exdate"] == exd].sort_values("strike")
            if len(slc) < 10:
                continue
            F = float(slc["forward_price_om"].iloc[0])
            T = float(slc["t_years"].iloc[0])
            r = float(slc["r_interp"].iloc[0])
            dte_val = int(slc["dte"].iloc[0])
            if abs(dte_val - 30) > 12 or T <= 0:
                continue
            slc = slc.drop_duplicates(subset=["strike"], keep="first")
            K = slc["strike"].to_numpy(dtype=float)
            Q = slc["mid"].to_numpy(dtype=float)
            if len(K) < 10:
                continue
            le = np.where(K <= F)[0]
            if len(le) == 0:
                continue
            K0 = K[le[-1]]
            dK = np.empty_like(K)
            dK[0] = K[1] - K[0]
            dK[-1] = K[-1] - K[-2]
            dK[1:-1] = 0.5 * (K[2:] - K[:-2])
            var_mf = (2.0 / T) * float(np.sum((dK / (K**2)) * np.exp(r * T) * Q)) - (1.0 / T) * ((F / K0 - 1.0) ** 2)
            if var_mf > 0:
                rows.append(
                    {
                        "date": dt,
                        "am_settlement": int(am_val),
                        "exdate": exd,
                        "dte": dte_val,
                        "n_strikes": int(len(K)),
                        "mf_iv": float(np.sqrt(var_mf)),
                        "mf_var": float(var_mf),
                    }
                )

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        sub = df[
            (~df["flag_any_quality_issue"])
            & (df["is_otm"])
            & (df["dte"].between(10, 60))
            & (df["mid"] > 0)
        ]
        if carry is not None:
            sub = pd.concat([carry, sub], ignore_index=True) if not sub.empty else carry
            carry = None
        if sub.empty:
            continue
        # Hold back the final date in the row group in case it continues in the next row group
        if rg < pf.num_row_groups - 1:
            last_dt = sub["date"].max()
            carry = sub[sub["date"] == last_dt].copy()
            sub = sub[sub["date"] < last_dt]
        if not sub.empty:
            _process_group_df(sub)

    if carry is not None and not carry.empty:
        _process_group_df(carry)

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res = res.sort_values(["date", "am_settlement"]).reset_index(drop=True)
    return res


def run_phase9_vrp() -> dict[str, Any]:
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    daily = load_daily_features().sort_values("date").reset_index(drop=True)
    r = daily["log_return"].to_numpy(dtype=float)
    c = daily["close"].to_numpy(dtype=float)

    # ── 1. VRP across all 6 maturities (ATM IV vs horizon-matched forward RV) ──
    mat_rows = []
    vrp_panel = daily[["date", "close", "vol_regime_trailing", "vol_regime_static", "vol_surface_missing_day"]].copy()
    vrp_panel["year"] = vrp_panel["date"].dt.year

    for cal_d, trd_h in MATURITY_MAP:
        iv_col = f"atm_iv_{cal_d}d"
        if iv_col not in daily.columns:
            continue
        iv = daily[iv_col].to_numpy(dtype=float)
        rv_zm = _compute_forward_rv(r, trd_h, zero_mean=True)
        rv_dm = _compute_forward_rv(r, trd_h, zero_mean=False)

        vrp_vol = iv - rv_zm
        vrp_var = iv**2 - rv_zm**2
        vrp_log = np.log((iv**2) / np.maximum(rv_zm**2, 1e-12))
        vrp_log = np.where(np.isfinite(iv) & np.isfinite(rv_zm), vrp_log, np.nan)

        vrp_panel[f"iv_{cal_d}d"] = iv
        vrp_panel[f"rv_fwd_zm_{cal_d}d"] = rv_zm
        vrp_panel[f"rv_fwd_dm_{cal_d}d"] = rv_dm
        vrp_panel[f"vrp_vol_{cal_d}d"] = vrp_vol
        vrp_panel[f"vrp_var_{cal_d}d"] = vrp_var
        vrp_panel[f"vrp_log_{cal_d}d"] = vrp_log

        maxlags = max(int(np.ceil(1.5 * trd_h)), 5)
        st_vol = _hac_mean_test(pd.Series(vrp_vol), maxlags=maxlags)
        st_var = _hac_mean_test(pd.Series(vrp_var), maxlags=maxlags)
        st_log = _hac_mean_test(pd.Series(vrp_log), maxlags=maxlags)

        # Non-overlapping sample robustness check
        no_idx = np.arange(0, len(vrp_vol), trd_h)
        no_vol = pd.Series(vrp_vol[no_idx]).dropna()
        no_var = pd.Series(vrp_var[no_idx]).dropna()
        no_t_vol = float(no_vol.mean() / (no_vol.std(ddof=1) / np.sqrt(len(no_vol)))) if len(no_vol) > 2 else np.nan

        mat_rows.append(
            {
                "cal_days": cal_d,
                "trading_days": trd_h,
                "n_obs": st_vol["n"],
                "mean_iv_pct": round(100.0 * float(np.nanmean(iv)), 2),
                "mean_rv_zm_pct": round(100.0 * float(np.nanmean(rv_zm)), 2),
                "mean_rv_dm_pct": round(100.0 * float(np.nanmean(rv_dm)), 2),
                "vrp_vol_mean_pts": round(100.0 * st_vol["mean"], 3),
                "vrp_vol_median_pts": round(100.0 * st_vol["median"], 3),
                "vrp_vol_pct_pos": round(st_vol["pct_positive"], 2),
                "vrp_vol_hac_t": round(st_vol["hac_t"], 3),
                "vrp_vol_hac_p": round(st_vol["hac_p"], 5),
                "vrp_var_mean_bp2": round(1e4 * st_var["mean"], 2),
                "vrp_var_median_bp2": round(1e4 * st_var["median"], 2),
                "vrp_var_hac_t": round(st_var["hac_t"], 3),
                "vrp_var_hac_p": round(st_var["hac_p"], 5),
                "vrp_log_mean": round(st_log["mean"], 4),
                "vrp_log_hac_t": round(st_log["hac_t"], 3),
                "non_overlap_n": int(len(no_vol)),
                "non_overlap_vol_mean_pts": round(100.0 * float(no_vol.mean()), 3),
                "non_overlap_vol_t": round(no_t_vol, 3),
                "non_overlap_var_mean_bp2": round(1e4 * float(no_var.mean()), 2),
            }
        )

    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(RESULTS_TABLES / "phase9_vrp_by_maturity.csv", index=False)

    # ── 2. Model-free 30d implied variance (AM vs PM separated!) ──
    print("[phase9] computing 30d model-free implied variance (AM vs PM)...", flush=True)
    mf = _compute_model_free_iv_30d()
    mf = mf.merge(vrp_panel[["date", "iv_30d", "rv_fwd_zm_30d", "vol_regime_static", "year"]], on="date", how="left")
    mf["mf_minus_atm_volpts"] = 100.0 * (mf["mf_iv"] - mf["iv_30d"])
    mf["mf_vrp_vol"] = mf["mf_iv"] - mf["rv_fwd_zm_30d"]
    mf["mf_vrp_var"] = mf["mf_var"] - mf["rv_fwd_zm_30d"] ** 2
    mf.to_csv(RESULTS_TABLES / "phase9_model_free_vrp_30d.csv", index=False)

    mf_summary = {}
    for am_val, label in [(0, "PM_NDXP"), (1, "AM_NDX")]:
        sub = mf[mf["am_settlement"] == am_val]
        if sub.empty:
            continue
        st_v = _hac_mean_test(sub["mf_vrp_vol"], maxlags=32)
        st_var = _hac_mean_test(sub["mf_vrp_var"], maxlags=32)
        mf_summary[label] = {
            "n_days": int(len(sub)),
            "mean_dte": round(float(sub["dte"].mean()), 2),
            "mean_mf_iv_pct": round(100.0 * float(sub["mf_iv"].mean()), 2),
            "mean_atm_iv_pct": round(100.0 * float(sub["iv_30d"].mean()), 2),
            "mean_mf_minus_atm_volpts": round(float(sub["mf_minus_atm_volpts"].mean()), 3),
            "mf_vrp_vol_mean_pts": round(100.0 * st_v["mean"], 3),
            "mf_vrp_vol_pct_pos": round(st_v["pct_positive"], 2),
            "mf_vrp_vol_hac_t": round(st_v["hac_t"], 3),
            "mf_vrp_var_mean_bp2": round(1e4 * st_var["mean"], 2),
            "mf_vrp_var_hac_t": round(st_var["hac_t"], 3),
        }

    # ── 3. VRP by market regime & by calendar year (30d / 21td horizon) ──
    reg_rows = []
    for reg_col in ("vol_regime_trailing", "vol_regime_static"):
        for reg_val, g in vrp_panel.groupby(reg_col):
            if reg_val in ("missing", "warmup"):
                continue
            sv = _hac_mean_test(g["vrp_vol_30d"], maxlags=32)
            svar = _hac_mean_test(g["vrp_var_30d"], maxlags=32)
            reg_rows.append(
                {
                    "regime_scheme": reg_col,
                    "regime": reg_val,
                    "n": sv["n"],
                    "mean_iv_30d_pct": round(100.0 * float(g["iv_30d"].mean()), 2),
                    "mean_rv_fwd_21d_pct": round(100.0 * float(g["rv_fwd_zm_30d"].mean()), 2),
                    "vrp_vol_mean_pts": round(100.0 * sv["mean"], 3),
                    "vrp_vol_median_pts": round(100.0 * sv["median"], 3),
                    "vrp_vol_pct_pos": round(sv["pct_positive"], 2),
                    "vrp_vol_hac_t": round(sv["hac_t"], 3),
                    "vrp_var_mean_bp2": round(1e4 * svar["mean"], 2),
                    "vrp_var_hac_t": round(svar["hac_t"], 3),
                }
            )
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(RESULTS_TABLES / "phase9_vrp_by_regime.csv", index=False)

    yr_rows = []
    for yr, g in vrp_panel.groupby("year"):
        sv = _hac_mean_test(g["vrp_vol_30d"], maxlags=32)
        svar = _hac_mean_test(g["vrp_var_30d"], maxlags=32)
        yr_rows.append(
            {
                "year": int(yr),
                "n": sv["n"],
                "mean_iv_30d_pct": round(100.0 * float(g["iv_30d"].mean()), 2),
                "mean_rv_fwd_21d_pct": round(100.0 * float(g["rv_fwd_zm_30d"].mean()), 2),
                "vrp_vol_mean_pts": round(100.0 * sv["mean"], 3),
                "vrp_vol_median_pts": round(100.0 * sv["median"], 3),
                "vrp_vol_pct_pos": round(sv["pct_positive"], 2),
                "vrp_vol_hac_t": round(sv["hac_t"], 3),
                "vrp_var_mean_bp2": round(1e4 * svar["mean"], 2),
                "vrp_var_hac_t": round(svar["hac_t"], 3),
            }
        )
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(RESULTS_TABLES / "phase9_vrp_by_year.csv", index=False)

    # ── 4. Persistence & autocorrelation ──
    vrp_panel["vrp_trailing_vol_30d"] = daily["vrp_trailing_vol_30d"]
    vrp_panel["vrp_trailing_var_30d"] = daily["vrp_trailing_var_30d"]

    lags = [1, 5, 10, 21, 42, 63]
    acf_rows = []
    persistence_summary = {}
    for col in ("vrp_trailing_vol_30d", "vrp_vol_30d", "vrp_trailing_var_30d", "vrp_var_30d"):
        s = vrp_panel[col].dropna()
        ar1 = float(s.autocorr(lag=1))
        hl = float(-np.log(2) / np.log(ar1)) if 0 < ar1 < 1 else np.nan
        lb = acorr_ljungbox(s, lags=[5, 21], return_df=True)
        persistence_summary[col] = {
            "ar1": round(ar1, 4),
            "half_life_td": round(hl, 2) if np.isfinite(hl) else None,
            "lb_p_lag5": round(float(lb.loc[5, "lb_pvalue"]), 6),
            "lb_p_lag21": round(float(lb.loc[21, "lb_pvalue"]), 6),
        }
        for lag in lags:
            acf_rows.append({"series": col, "lag": lag, "acf": round(float(s.autocorr(lag=lag)), 4)})
    pd.DataFrame(acf_rows).to_csv(RESULTS_TABLES / "phase9_persistence_acf.csv", index=False)

    # ── 5. Mincer-Zarnowitz unbiasedness & predictability regressions (HAC) ──
    pred_rows = []

    def _run_reg(name: str, y_s: pd.Series, X_df: pd.DataFrame, maxlags: int, test_mz: bool = False) -> dict[str, Any]:
        tmp = pd.concat([y_s.rename("y"), X_df], axis=1).dropna()
        X = sm.add_constant(tmp[X_df.columns])
        res = sm.OLS(tmp["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        row = {
            "model": name,
            "n": int(res.nobs),
            "hac_lags": int(maxlags),
            "r2": round(float(res.rsquared), 4),
            "adj_r2": round(float(res.rsquared_adj), 4),
        }
        for c_name in X.columns:
            row[f"beta_{c_name}"] = round(float(res.params[c_name]), 5)
            row[f"t_{c_name}"] = round(float(res.tvalues[c_name]), 3)
            row[f"p_{c_name}"] = round(float(res.pvalues[c_name]), 5)
        if test_mz and len(X_df.columns) == 1:
            slope_name = X_df.columns[0]
            wt = res.wald_test(f"const = 0, {slope_name} = 1", scalar=True)
            row["mz_joint_wald_stat"] = round(float(wt.statistic), 3)
            row["mz_joint_wald_p"] = round(float(wt.pvalue), 5)
        return row

    # Mincer-Zarnowitz in variance space: RV_fwd^2 = alpha + beta * IV^2
    pred_rows.append(
        _run_reg(
            "MZ_30d_var: rv_fwd^2 ~ iv_30d^2",
            vrp_panel["rv_fwd_zm_30d"] ** 2,
            pd.DataFrame({"iv_30d_sq": vrp_panel["iv_30d"] ** 2}),
            maxlags=32,
            test_mz=True,
        )
    )
    pred_rows.append(
        _run_reg(
            "MZ_30d_vol: rv_fwd ~ iv_30d",
            vrp_panel["rv_fwd_zm_30d"],
            pd.DataFrame({"iv_30d": vrp_panel["iv_30d"]}),
            maxlags=32,
            test_mz=True,
        )
    )
    pred_rows.append(
        _run_reg(
            "MZ_91d_var: rv_fwd^2 ~ iv_91d^2",
            vrp_panel["rv_fwd_zm_91d"] ** 2,
            pd.DataFrame({"iv_91d_sq": vrp_panel["iv_91d"] ** 2}),
            maxlags=95,
            test_mz=True,
        )
    )

    # Does trailing VRP predict ex-post VRP?
    pred_rows.append(
        _run_reg(
            "VRP_pred: vrp_expost_vol_30d ~ vrp_trailing_vol_30d",
            vrp_panel["vrp_vol_30d"],
            pd.DataFrame({"vrp_trail": vrp_panel["vrp_trailing_vol_30d"]}),
            maxlags=32,
        )
    )
    pred_rows.append(
        _run_reg(
            "VRP_pred: vrp_expost_var_30d ~ vrp_trailing_var_30d",
            vrp_panel["vrp_var_30d"],
            pd.DataFrame({"vrp_trail_var": vrp_panel["vrp_trailing_var_30d"]}),
            maxlags=32,
        )
    )

    # BTZ (2009)-style equity return predictability from trailing VRP
    for h in (21, 63, 91):
        ret_fwd = np.full(len(c), np.nan)
        for t in range(len(c) - h):
            ret_fwd[t] = np.log(c[t + h] / c[t])
        pred_rows.append(
            _run_reg(
                f"BTZ_ret_{h}d: ret_fwd_{h}d ~ vrp_trailing_var_30d",
                pd.Series(ret_fwd),
                pd.DataFrame({"vrp_trail_var": vrp_panel["vrp_trailing_var_30d"]}),
                maxlags=int(np.ceil(1.5 * h)),
            )
        )

    pd.DataFrame(pred_rows).to_csv(RESULTS_TABLES / "phase9_mz_and_predictability.csv", index=False)
    vrp_panel.to_parquet(RESULTS_TABLES / "phase9_vrp_panel.parquet", index=False)

    summary = {
        "vrp_by_maturity": mat_rows,
        "model_free_30d_summary": mf_summary,
        "vrp_by_regime": reg_rows,
        "vrp_by_year": yr_rows,
        "persistence": persistence_summary,
        "mz_and_predictability": pred_rows,
    }
    (RESULTS_TABLES / "phase9_summary.json").write_text(json.dumps(summary, indent=2))
    print("[saved] phase9 tables and phase9_summary.json", flush=True)
    return summary


if __name__ == "__main__":
    run_phase9_vrp()
