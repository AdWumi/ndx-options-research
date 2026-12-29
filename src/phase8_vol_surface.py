"""Phase 8 — Implied Volatility Surface Analysis.

Covers:
  1. Volatility smile & skew: cross-sectional smiles, SVI calibration across market regimes,
     matched-strike call vs put IV differences (AM vs PM), skew & curvature evolution.
  2. Term structure: all 11 standardized tenors by regime, contango vs backwardation/inversion.
  3. Volatility dynamics: stress-episode surface shifts, PCA on ΔIV, and Newey-West HAC
     predictive regressions testing whether skew and term structure forecast future RV / returns.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.calculations import fit_raw_svi_slice
from src.data_loading import (
    RESULTS_TABLES,
    load_daily_features,
    load_processed,
    load_research_dataset,
)

REGIME_DATES = [
    ("pre_covid_calm", "2020-01-17"),
    ("covid_peak_stress", "2020-03-16"),
    ("bear_2022_elevated", "2022-06-16"),
    ("rally_2024_calm", "2024-06-14"),
    ("unwind_2024_spike", "2024-08-05"),
]


def _pick_target_expiry(day_df: pd.DataFrame, target_dte: int = 30) -> pd.Timestamp:
    exdates = day_df[["exdate", "dte"]].drop_duplicates()
    idx = (exdates["dte"] - target_dte).abs().idxmin()
    return exdates.loc[idx, "exdate"]


def _newey_west_ols(
    df: pd.DataFrame, y_col: str, x_cols: list[str], maxlags: int
) -> dict[str, Any]:
    sub = df[[y_col] + x_cols].dropna()
    X = sm.add_constant(sub[x_cols])
    y = sub[y_col]
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    out = {
        "y": y_col,
        "x": "+".join(x_cols),
        "n": int(res.nobs),
        "hac_lags": int(maxlags),
        "r2": round(float(res.rsquared), 4),
        "adj_r2": round(float(res.rsquared_adj), 4),
    }
    for col in ["const"] + x_cols:
        out[f"beta_{col}"] = round(float(res.params[col]), 5)
        out[f"t_{col}"] = round(float(res.tvalues[col]), 3)
        out[f"p_{col}"] = round(float(res.pvalues[col]), 5)
    return out


def run_phase8_analysis() -> dict[str, Any]:
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    daily = load_daily_features().sort_values("date").reset_index(drop=True)
    vs = load_processed("vol_surface_std").sort_values(["date", "days", "cp_flag", "delta"])

    # ── 1A. Regime smile slices & SVI calibration (PM ~30d + AM nearest monthly) ──
    svi_rows = []
    smile_parts = []
    cp_iv_rows = []

    for label, dt_str in REGIME_DATES:
        day_all = load_research_dataset(
            start_date=dt_str,
            end_date=dt_str,
            clean_only=True,
            columns=[
                "date", "exdate", "dte", "eff_days", "t_years", "am_settlement", "root",
                "cp_flag", "strike", "forward_price_om", "log_moneyness", "forward_moneyness",
                "impl_volatility", "total_variance", "vega", "rel_spread", "is_otm",
            ],
        )
        for am_val, settl_label in [(0, "PM_NDXP"), (1, "AM_NDX")]:
            sub_s = day_all[day_all["am_settlement"] == am_val]
            if sub_s.empty:
                continue
            exd = _pick_target_expiry(sub_s, target_dte=30)
            slc = sub_s[sub_s["exdate"] == exd].copy()

            # Matched-strike call vs put IV check before taking OTM wing
            c_s = slc[slc["cp_flag"] == "C"][["strike", "log_moneyness", "impl_volatility", "rel_spread"]].rename(
                columns={"impl_volatility": "iv_c", "rel_spread": "rs_c"}
            )
            p_s = slc[slc["cp_flag"] == "P"][["strike", "impl_volatility", "rel_spread"]].rename(
                columns={"impl_volatility": "iv_p", "rel_spread": "rs_p"}
            )
            mp = c_s.merge(p_s, on="strike", how="inner")
            mp = mp[mp["log_moneyness"].abs() <= 0.10]
            if len(mp) >= 3:
                diff = mp["iv_c"] - mp["iv_p"]
                cp_iv_rows.append(
                    {
                        "regime_label": label,
                        "date": dt_str,
                        "exdate": exd.strftime("%Y-%m-%d"),
                        "dte": int(slc["dte"].iloc[0]),
                        "settlement": settl_label,
                        "n_pairs_atm10": int(len(mp)),
                        "mean_iv_call_minus_put_bps": round(float(1e4 * diff.mean()), 2),
                        "median_iv_call_minus_put_bps": round(float(1e4 * diff.median()), 2),
                        "max_abs_diff_bps": round(float(1e4 * diff.abs().max()), 2),
                    }
                )

            # Build clean OTM smile for SVI calibration (tight spreads & reasonable wings)
            otm = slc[
                slc["is_otm"]
                & (slc["rel_spread"] <= 0.50)
                & (slc["log_moneyness"].between(-0.45, 0.25))
            ].sort_values("log_moneyness")

            if len(otm) >= 8:
                wt = np.where(otm["rel_spread"] > 0.005, 1.0 / otm["rel_spread"], 200.0)
                fit = fit_raw_svi_slice(
                    otm["log_moneyness"].to_numpy(),
                    otm["total_variance"].to_numpy(),
                    weights=wt,
                )
                dte_val = int(otm["dte"].iloc[0])
                t_val = float(otm["t_years"].iloc[0])
                # Convert RMSE in total variance to approximate IV RMSE (vol points)
                atm_iv_approx = float(otm.iloc[(otm["log_moneyness"].abs()).argmin()]["impl_volatility"])
                iv_rmse_pts = 100.0 * fit["rmse_w"] / max(2.0 * atm_iv_approx * t_val, 1e-6)
                svi_rows.append(
                    {
                        "regime_label": label,
                        "date": dt_str,
                        "exdate": exd.strftime("%Y-%m-%d"),
                        "dte": dte_val,
                        "settlement": settl_label,
                        "n_strikes": int(len(otm)),
                        "atm_iv_pct": round(100.0 * atm_iv_approx, 2),
                        "a": round(fit["a"], 6),
                        "b": round(fit["b"], 5),
                        "rho": round(fit["rho"], 4),
                        "m": round(fit["m"], 5),
                        "sigma": round(fit["sigma"], 5),
                        "rmse_w": round(fit["rmse_w"], 7),
                        "approx_iv_rmse_volpts": round(iv_rmse_pts, 3),
                        "success": bool(fit["success"]),
                    }
                )
                otm["regime_label"] = label
                otm["settlement"] = settl_label
                smile_parts.append(otm)

    svi_df = pd.DataFrame(svi_rows)
    svi_df.to_csv(RESULTS_TABLES / "phase8_svi_fits.csv", index=False)
    cp_iv_df = pd.DataFrame(cp_iv_rows)
    cp_iv_df.to_csv(RESULTS_TABLES / "phase8_call_put_iv_diff.csv", index=False)
    if smile_parts:
        pd.concat(smile_parts, ignore_index=True).to_parquet(
            RESULTS_TABLES / "phase8_smile_slices.parquet", index=False
        )

    # ── 1B. Skew & curvature summary across volatility regimes ──
    skew_by_reg = (
        daily[daily["vol_regime_static"] != "missing"]
        .groupby("vol_regime_static")[
            ["atm_iv_30d", "skew_25d_30d", "skew_10d_30d", "butterfly_25d_30d",
             "skew_25d_91d", "butterfly_25d_91d", "iv_term_slope_91_30", "iv_term_slope_365_30"]
        ]
        .agg(["count", "mean", "median"])
    )
    skew_by_reg.columns = [f"{a}_{b}" for a, b in skew_by_reg.columns]
    skew_by_reg.to_csv(RESULTS_TABLES / "phase8_skew_by_regime.csv")

    # ── 2. Term structure across all 11 standardized tenors by regime ──
    atm_all = (
        vs[(~vs["is_null_iv"]) & (vs["delta"].abs() == 50)]
        .groupby(["date", "days"])["impl_volatility"]
        .mean()
        .reset_index()
        .merge(daily[["date", "vol_regime_static", "vol_regime_trailing"]], on="date", how="left")
    )
    ts_all = (
        atm_all.groupby("days")["impl_volatility"]
        .agg(["mean", "median", "std", lambda s: s.quantile(0.10), lambda s: s.quantile(0.90)])
        .reset_index()
    )
    ts_all.columns = ["days", "mean", "median", "std", "p10", "p90"]
    ts_reg = (
        atm_all[atm_all["vol_regime_static"] != "missing"]
        .groupby(["vol_regime_static", "days"])["impl_volatility"]
        .mean()
        .unstack("vol_regime_static")
        .reset_index()
    )
    ts_merged = ts_all.merge(ts_reg, on="days", how="left")
    ts_merged.to_csv(RESULTS_TABLES / "phase8_term_structure_by_regime.csv", index=False)

    valid_d = daily[~daily["vol_surface_missing_day"]].copy()
    pct_inv_30_91 = 100.0 * float((valid_d["atm_iv_30d"] > valid_d["atm_iv_91d"]).mean())
    pct_inv_10_30 = 100.0 * float((valid_d["atm_iv_10d"] > valid_d["atm_iv_30d"]).mean())
    pct_inv_30_365 = 100.0 * float((valid_d["atm_iv_30d"] > valid_d["atm_iv_365d"]).mean())
    inv_by_reg = (
        valid_d.groupby("vol_regime_static")["is_term_inverted"]
        .mean()
        .mul(100.0)
        .round(2)
        .to_dict()
    )

    # ── 3A. Stress-episode surface shifts & PCA on ΔIV ──
    piv = vs.pivot_table(
        index="date", columns=["days", "cp_flag", "delta"], values="impl_volatility"
    ).sort_index()
    piv_complete = piv.dropna(how="any")
    # Compute ΔIV only across adjacent rows of complete panel (skipping the 17 missing 2020 dates)
    date_pos = {dt: i for i, dt in enumerate(sorted(daily["date"].unique()))}
    comp_dates = piv_complete.index.tolist()
    is_adj = [i > 0 and (date_pos[comp_dates[i]] - date_pos[comp_dates[i - 1]] == 1) for i in range(len(comp_dates))]
    d_iv = piv_complete.diff().iloc[[i for i, ok in enumerate(is_adj) if ok]]

    X = d_iv.to_numpy(dtype=float)
    X_centered = X - X.mean(axis=0, keepdims=True)
    # SVD PCA
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    ev = (S**2) / (len(X_centered) - 1)
    ev_ratio = ev / ev.sum()
    pca_var_df = pd.DataFrame(
        {
            "component": [f"PC{i+1}" for i in range(10)],
            "explained_var_pct": np.round(100.0 * ev_ratio[:10], 3),
            "cumulative_var_pct": np.round(100.0 * np.cumsum(ev_ratio[:10]), 3),
        }
    )
    pca_var_df.to_csv(RESULTS_TABLES / "phase8_pca_variance.csv", index=False)

    # Save PC1-PC3 loadings for visualization
    load_df = pd.DataFrame(
        Vt[:3].T,
        columns=["PC1", "PC2", "PC3"],
        index=pd.MultiIndex.from_tuples(piv_complete.columns, names=["days", "cp_flag", "delta"]),
    ).reset_index()
    # Fix sign convention: PC1 positive mean (level up), PC2 positive slope (long - short)
    if load_df["PC1"].mean() < 0:
        load_df["PC1"] *= -1
    if load_df[load_df["days"] >= 365]["PC2"].mean() < load_df[load_df["days"] <= 30]["PC2"].mean():
        load_df["PC2"] *= -1
    load_df.to_csv(RESULTS_TABLES / "phase8_pca_loadings.csv", index=False)

    # Stress shifts (specific episodes)
    shift_rows = []
    for ep_name, d0, d1 in [
        ("COVID_Crash", "2020-02-19", "2020-03-16"),
        ("Bear_2022_Leg", "2022-03-29", "2022-06-16"),
        ("Aug_2024_Unwind", "2024-07-10", "2024-08-05"),
    ]:
        r0 = daily.loc[daily["date"] == pd.Timestamp(d0)]
        r1 = daily.loc[daily["date"] == pd.Timestamp(d1)]
        if len(r0) and len(r1):
            r0, r1 = r0.iloc[0], r1.iloc[0]
            shift_rows.append(
                {
                    "episode": ep_name,
                    "start_date": d0,
                    "end_date": d1,
                    "spot_chg_pct": round(100.0 * (r1["close"] / r0["close"] - 1.0), 2),
                    "d_atm_iv_10d_volpts": round(100.0 * (r1["atm_iv_10d"] - r0["atm_iv_10d"]), 2),
                    "d_atm_iv_30d_volpts": round(100.0 * (r1["atm_iv_30d"] - r0["atm_iv_30d"]), 2),
                    "d_atm_iv_91d_volpts": round(100.0 * (r1["atm_iv_91d"] - r0["atm_iv_91d"]), 2),
                    "d_atm_iv_365d_volpts": round(100.0 * (r1["atm_iv_365d"] - r0["atm_iv_365d"]), 2),
                    "d_term_slope_91_30": round(100.0 * (r1["iv_term_slope_91_30"] - r0["iv_term_slope_91_30"]), 2),
                    "d_skew_25d_30d": round(100.0 * (r1["skew_25d_30d"] - r0["skew_25d_30d"]), 2),
                }
            )
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(RESULTS_TABLES / "phase8_surface_regime_shifts.csv", index=False)

    # ── 3B. Predictive regressions (Newey-West HAC) ──
    reg_df = daily.copy()
    r = reg_df["log_return"]
    for h in (21, 63):
        # Exact forward realized volatility over days t+1..t+h (zero-mean, annualized)
        r2 = r.pow(2).to_numpy()
        rv_fwd = np.full(len(reg_df), np.nan)
        ret_fwd = np.full(len(reg_df), np.nan)
        c_arr = reg_df["close"].to_numpy()
        for t in range(len(reg_df) - h):
            rv_fwd[t] = np.sqrt((252.0 / h) * np.nansum(r2[t + 1 : t + h + 1]))
            ret_fwd[t] = np.log(c_arr[t + h] / c_arr[t])
        reg_df[f"rv_fwd_{h}d"] = rv_fwd
        reg_df[f"ret_fwd_{h}d"] = ret_fwd

    pred_rows = [
        _newey_west_ols(reg_df, "rv_fwd_21d", ["atm_iv_30d"], maxlags=32),
        _newey_west_ols(reg_df, "rv_fwd_21d", ["skew_25d_30d"], maxlags=32),
        _newey_west_ols(reg_df, "rv_fwd_21d", ["iv_term_slope_91_30"], maxlags=32),
        _newey_west_ols(
            reg_df, "rv_fwd_21d",
            ["atm_iv_30d", "rv_cc_21d", "skew_25d_30d", "iv_term_slope_91_30"],
            maxlags=32,
        ),
        _newey_west_ols(
            reg_df, "rv_fwd_63d",
            ["atm_iv_60d", "rv_cc_63d", "skew_25d_30d", "iv_term_slope_91_30"],
            maxlags=95,
        ),
        _newey_west_ols(reg_df, "ret_fwd_21d", ["skew_25d_30d", "iv_term_slope_91_30"], maxlags=32),
        _newey_west_ols(reg_df, "ret_fwd_63d", ["skew_25d_30d", "iv_term_slope_91_30"], maxlags=95),
    ]
    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(RESULTS_TABLES / "phase8_predictive_regs.csv", index=False)

    summary = {
        "svi_fits": svi_rows,
        "call_put_iv_diff_summary": cp_iv_rows,
        "term_structure_inversions_pct": {
            "iv_10d_gt_30d": round(pct_inv_10_30, 2),
            "iv_30d_gt_91d": round(pct_inv_30_91, 2),
            "iv_30d_gt_365d": round(pct_inv_30_365, 2),
            "iv_30d_gt_91d_by_static_regime": inv_by_reg,
        },
        "pca_n_adj_days": int(len(d_iv)),
        "pca_n_surface_points": int(d_iv.shape[1]),
        "pca_variance_top5": pca_var_df.head(5).to_dict(orient="records"),
        "stress_episode_shifts": shift_rows,
        "predictive_regressions": pred_rows,
    }
    (RESULTS_TABLES / "phase8_summary.json").write_text(json.dumps(summary, indent=2))
    print("[saved] phase8 tables and phase8_summary.json", flush=True)
    return summary


if __name__ == "__main__":
    run_phase8_analysis()
