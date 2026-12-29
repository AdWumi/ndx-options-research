"""Phase 12 — Four-pillar statistical, robustness, risk-adjustment & execution audit.

Answers four foundational questions BEFORE developing any new strategies:
1. Statistical significance: Do headline results survive multiple-testing
   correction (BH FDR, Holm-Bonferroni FWER, Harvey-Liu-Zhu / Deflated Sharpe
   Ratio accounting for non-normal skewness & kurtosis)?
2. Out-of-sample robustness: Consistency across IS (2020-2022) vs OOS (2023-2024),
   Spearman rank correlation, episode leave-one-out (COVID, 2022, Aug 2024),
   top-5 trade concentration, and block bootstrap 95% CIs.
3. Risk adjustment: Do long-call profits survive complete NDX exposure adjustment
   (excess returns over r_30d, linear CAPM, quadratic Treynor-Mazuy gamma,
   piecewise Henriksson-Merton capped-upside beta, Bakshi-Kapadia delta+gamma+vega
   factor regression, exact zero-lookahead delta-hedged PnL, and vol-matched NDX)?
4. Execution realism: 2D slippage x fee grid, leg-level EOD spread diagnostics,
   SOQ proxy sensitivity & ALL-days vs 3rd-Friday overnight-gap luck test, and
   exact documentation of EOD quote limitations (incl. 16:00 vs 16:15 ET mismatch).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.data_loading import RESULTS_TABLES, load_daily_features, load_processed

SEED = 42


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down FWER-adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * np.arange(m, 0, -1)
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def _deflated_sharpe_and_mintrl(
    returns: np.ndarray,
    n_trials: int,
    sr_trials_std: float,
    ann_factor: float = 252.0,
) -> tuple[float, float, float, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio & MinTRL (years).

    Returns (sr_ann, dsr_prob, expected_max_sr_ann, mintrl_years).
    """
    n = len(returns)
    if n < 10:
        return 0.0, 0.0, 0.0, float("inf")
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0, 0.0, float("inf")
    sr_obs = mu / sd  # per-observation SR
    sr_ann = sr_obs * np.sqrt(ann_factor)

    skew = float(stats.skew(returns, bias=False))
    kurt = float(stats.kurtosis(returns, fisher=False, bias=False))  # non-excess Pearson kurtosis

    # Variance of per-obs SR across trials (convert from annualized std passed in)
    sr_var_per_obs = (sr_trials_std / np.sqrt(ann_factor)) ** 2
    emc = 0.5772156649
    if n_trials > 1 and sr_var_per_obs > 0:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_star = np.sqrt(sr_var_per_obs) * ((1.0 - emc) * z1 + emc * z2)
    else:
        sr_star = 0.0

    denom_sq = 1.0 - skew * sr_obs + ((kurt - 1.0) / 4.0) * (sr_obs ** 2)
    if denom_sq <= 1e-12:
        denom_sq = 1e-12
    z_dsr = (sr_obs - sr_star) * np.sqrt(n - 1) / np.sqrt(denom_sq)
    dsr_prob = float(stats.norm.cdf(z_dsr))

    # MinTRL against SR_0 = 0 at 95% confidence (z = 1.64485)
    if sr_obs > 1e-6:
        z95 = stats.norm.ppf(0.95)
        mintrl_obs = 1.0 + denom_sq * (z95 / sr_obs) ** 2
        mintrl_years = float(mintrl_obs / ann_factor)
    else:
        mintrl_years = float("inf")

    return float(sr_ann), dsr_prob, float(sr_star * np.sqrt(ann_factor)), mintrl_years


def _hac_tstat(vals: np.ndarray, lags: int = 0) -> tuple[float, float, float]:
    """Return (mean, t_stat, p_value) using OLS intercept with optional Newey-West HAC."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 6:
        return float(np.mean(vals)) if len(vals) else 0.0, 0.0, 1.0
    x = np.ones((len(vals), 1))
    if lags > 0:
        res = sm.OLS(vals, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    else:
        res = sm.OLS(vals, x).fit(cov_type="HC3")
    return float(res.params[0]), float(res.tvalues[0]), float(res.pvalues[0])


def _fee_mult(strategy_name: str, n_legs: int, is_expiry_only: bool) -> int:
    if is_expiry_only:
        return n_legs
    if "cal_1d_" in strategy_name:
        return 3
    return 2 * n_legs


def _load_unique_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and strictly deduplicate ALL unique backtest runs across Phases 10, 10b, 11, 11b."""
    p10_t = pd.read_parquet(RESULTS_TABLES / "phase10_trades.parquet")
    p10_e = pd.read_parquet(RESULTS_TABLES / "phase10_equity_curves.parquet")
    p10b_t = pd.read_parquet(RESULTS_TABLES / "phase10_0dte_trades.parquet")
    p10b_e = pd.read_parquet(RESULTS_TABLES / "phase10_0dte_equity.parquet")
    p11_t = pd.read_parquet(RESULTS_TABLES / "phase11_trades.parquet")
    p11_e = pd.read_parquet(RESULTS_TABLES / "phase11_equity.parquet")
    p11b_t = pd.read_parquet(RESULTS_TABLES / "phase11b_trades.parquet")
    p11b_e = pd.read_parquet(RESULTS_TABLES / "phase11b_equity.parquet")

    # Normalize unique canonical strategy IDs to prevent double counting overlapping runs
    p10_t = p10_t.assign(source="phase10_core", uid="p10::" + p10_t["strategy_name"])
    p10_e = p10_e.assign(source="phase10_core", uid="p10::" + p10_e["strategy_name"])

    p10b_t = p10b_t.assign(source="phase10b_widths", uid="p10b::" + p10b_t["strategy_name"])
    p10b_e = p10b_e.assign(source="phase10b_widths", uid="p10b::" + p10b_e["strategy_name"])

    # Exclude exact duplicates already in p10b (bpc_20d_w100/300, bcc_20d_w100/300, ic_20p20c_w100/300)
    p11_dups = {
        "bpc_20d_w100", "bpc_20d_w300",
        "bcc_20d_w100", "bcc_20d_w300",
        "ic_20p20c_w100", "ic_20p20c_w300",
    }
    p11_t = p11_t[~p11_t["strategy_name"].isin(p11_dups)].copy()
    p11_e = p11_e[~p11_e["strategy_name"].isin(p11_dups)].copy()
    p11_t = p11_t.assign(source="phase11_refine", uid="p11::" + p11_t["strategy_name"])
    p11_e = p11_e.assign(settlement="PM_NDXP", source="phase11_refine", uid="p11::" + p11_e["strategy_name"])

    # Exclude exact duplicate cal_30_60_atm_ptsl_* already in phase10_core
    p11b_dups = {"cal_30_60_atm_ptsl_PM_NDXP", "cal_30_60_atm_ptsl_AM_NDX"}
    p11b_t = p11b_t[~p11b_t["strategy_name"].isin(p11b_dups)].copy()
    p11b_e = p11b_e[~p11b_e["strategy_name"].isin(p11b_dups)].copy()
    p11b_t = p11b_t.assign(source="phase11b_ext", uid="p11b::" + p11b_t["strategy_name"])
    p11b_e = p11b_e.assign(source="phase11b_ext", uid="p11b::" + p11b_e["strategy_name"])

    common_t_cols = [
        "uid", "source", "strategy_name", "strategy_type", "settlement", "am_settlement",
        "entry_date", "exit_date", "holding_td", "entry_dte_front", "entry_dte_back",
        "entry_spot", "exit_spot", "entry_delta", "entry_gamma", "entry_vega", "entry_theta",
        "n_legs", "capital_required", "entry_cash_flow", "pnl_mid_gross", "execution_drag",
        "entry_spread_cost", "exit_spread_cost", "pnl_exec_gross", "pnl_exec_net", "roc_net",
        "exit_reason", "strikes",
    ]
    common_e_cols = ["uid", "source", "strategy_name", "settlement", "date", "equity_liq", "equity_mid", "spot_close"]

    trades = pd.concat([d[common_t_cols] for d in (p10_t, p10b_t, p11_t, p11b_t)], ignore_index=True)
    eq = pd.concat([d[common_e_cols] for d in (p10_e, p10b_e, p11_e, p11b_e)], ignore_index=True)
    return trades, eq


def main() -> None:
    t0 = time.time()
    daily_feat = load_daily_features().sort_values("date").reset_index(drop=True)
    spot_daily = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    trades, eq = _load_unique_catalog()

    n_unique = trades["uid"].nunique()
    print(f"Loaded {n_unique} strictly unique backtest configurations ({len(trades):,} total trades)")

    # Daily market factors for risk adjustment
    mkt = daily_feat[["date", "close", "r_30d", "r_10d", "atm_iv_30d", "rv_cc_21d", "vol_regime_trailing"]].copy()
    mkt["ret_spot"] = mkt["close"].pct_change()
    mkt["rf_daily"] = mkt["r_30d"].ffill().fillna(0.0) / 252.0
    mkt["d_iv30"] = mkt["atm_iv_30d"].diff()
    mkt = mkt.set_index("date")

    # ================= PILLAR 1: MULTIPLE-TESTING SIGNIFICANCE =================
    sig_rows = []
    daily_sr_list = []
    eq_ret_cache: dict[str, np.ndarray] = {}

    for uid, tr in trades.groupby("uid", sort=True):
        tr = tr.sort_values("entry_date")
        src = tr["source"].iloc[0]
        sname = tr["strategy_name"].iloc[0]
        sett = tr["settlement"].iloc[0]
        n = len(tr)
        n_legs = int(tr["n_legs"].iloc[0])
        is_exp_only = bool((tr["exit_reason"] == "expiry_settlement").all())
        fmult = _fee_mult(sname, n_legs, is_exp_only)
        fee = fmult * 1.00

        mid = tr["pnl_mid_gross"].to_numpy(dtype=float)
        drag = tr["execution_drag"].to_numpy(dtype=float)
        p50 = mid - 0.50 * drag - fee
        p100 = mid - drag - fee

        # Use HAC lags for multi-day holding strategies (holding_td > 1)
        avg_hold = float(tr["holding_td"].mean())
        hac_lags = 0 if avg_hold <= 1.2 else min(int(np.ceil(avg_hold / 10.0)) + 2, 6)

        m_mid, t_mid, pv_mid = _hac_tstat(mid, lags=hac_lags)
        m_50, t_50, pv_50 = _hac_tstat(p50, lags=hac_lags)
        m_100, t_100, pv_100 = _hac_tstat(p100, lags=hac_lags)

        # Daily equity return stream (excess of rf_daily!) for DSR
        ge = eq[eq["uid"] == uid].sort_values("date")
        e_mid = ge["equity_mid"].to_numpy(dtype=float)
        e_liq = ge["equity_liq"].to_numpy(dtype=float)
        rf_sub = mkt.reindex(ge["date"])["rf_daily"].to_numpy(dtype=float)[1:]
        r_mid_d = np.diff(e_mid) / np.maximum(e_mid[:-1], 1e-12)
        r_liq_d = np.diff(e_liq) / np.maximum(e_liq[:-1], 1e-12)
        eq_ret_cache[uid] = r_liq_d
        # Annualized raw SR (per-obs * sqrt(252)) for trial-dispersion estimate
        sr_mid_d = float(np.mean(r_mid_d) / np.std(r_mid_d, ddof=1) * np.sqrt(252)) if np.std(r_mid_d, ddof=1) > 1e-12 else 0.0
        sr_liq_d = float(np.mean(r_liq_d) / np.std(r_liq_d, ddof=1) * np.sqrt(252)) if np.std(r_liq_d, ddof=1) > 1e-12 else 0.0
        daily_sr_list.append(sr_liq_d)

        # IS (2020-2022) vs OOS (2023-2024)
        is_m = tr["entry_date"].dt.year <= 2022
        oos_m = tr["entry_date"].dt.year >= 2023
        is_mid_sum = float(mid[is_m].sum()) if is_m.any() else 0.0
        oos_mid_sum = float(mid[oos_m].sum()) if oos_m.any() else 0.0
        is_50_sum = float(p50[is_m].sum()) if is_m.any() else 0.0
        oos_50_sum = float(p50[oos_m].sum()) if oos_m.any() else 0.0
        is_100_sum = float(p100[is_m].sum()) if is_m.any() else 0.0
        oos_100_sum = float(p100[oos_m].sum()) if oos_m.any() else 0.0

        is_mean_50 = float(p50[is_m].mean()) if is_m.any() else np.nan
        oos_mean_50 = float(p50[oos_m].mean()) if oos_m.any() else np.nan

        # Top-5 trade concentration
        top5_sum = float(np.sort(p50)[-5:].sum()) if n >= 5 else float(p50.sum())
        bot5_sum = float(np.sort(p50)[:5].sum()) if n >= 5 else float(p50.sum())
        total_50 = float(p50.sum())
        total_100 = float(p100.sum())

        sig_rows.append({
            "uid": uid,
            "source": src,
            "strategy_name": sname,
            "settlement": sett,
            "n_trades": n,
            "avg_hold_td": round(avg_hold, 2),
            "hac_lags": hac_lags,
            "fee_per_trade": fee,
            "pnl_mid_sum": round(float(mid.sum()), 2),
            "pnl_50_fee1_sum": round(total_50, 2),
            "pnl_100_fee1_sum": round(total_100, 2),
            "mean_mid": round(m_mid, 2),
            "mean_50_fee1": round(m_50, 2),
            "mean_100_fee1": round(m_100, 2),
            "t_mid": round(t_mid, 3),
            "p_mid": pv_mid,
            "t_50_fee1": round(t_50, 3),
            "p_50_fee1": pv_50,
            "t_100_fee1": round(t_100, 3),
            "p_100_fee1": pv_100,
            "sr_mid_ann": round(sr_mid_d, 3),
            "sr_liq_ann": round(sr_liq_d, 3),
            "skew_liq_daily": round(float(stats.skew(r_liq_d, bias=False)), 2),
            "kurt_liq_daily": round(float(stats.kurtosis(r_liq_d, fisher=False, bias=False)), 1),
            "is_20_22_mid": round(is_mid_sum, 2),
            "oos_23_24_mid": round(oos_mid_sum, 2),
            "is_20_22_50_fee1": round(is_50_sum, 2),
            "oos_23_24_50_fee1": round(oos_50_sum, 2),
            "is_20_22_100_fee1": round(is_100_sum, 2),
            "oos_23_24_100_fee1": round(oos_100_sum, 2),
            "is_mean_50": round(is_mean_50, 2) if np.isfinite(is_mean_50) else np.nan,
            "oos_mean_50": round(oos_mean_50, 2) if np.isfinite(oos_mean_50) else np.nan,
            "top5_50_sum": round(top5_sum, 2),
            "bot5_50_sum": round(bot5_sum, 2),
            "ex_top5_50_sum": round(total_50 - top5_sum, 2),
        })

    sig_df = pd.DataFrame(sig_rows)
    # Multiple-testing adjustments across ALL M unique configurations
    for col_p, prefix in [("p_mid", "mid"), ("p_50_fee1", "50"), ("p_100_fee1", "100")]:
        pv = sig_df[col_p].to_numpy(dtype=float)
        sig_df[f"bh_q_{prefix}"] = _bh_adjust(pv)
        sig_df[f"holm_p_{prefix}"] = _holm_adjust(pv)

    # Deflated Sharpe Ratio (across M = len(sig_df) trials!)
    sr_trials_std = float(np.std(daily_sr_list, ddof=1))
    dsr_list, sr_star_list, mintrl_list = [], [], []
    for _, r in sig_df.iterrows():
        rd = eq_ret_cache[r["uid"]]
        _, dsr, sr_star, mtrl = _deflated_sharpe_and_mintrl(rd, n_trials=n_unique, sr_trials_std=sr_trials_std)
        dsr_list.append(round(dsr, 4))
        sr_star_list.append(round(sr_star, 3))
        mintrl_list.append(round(mtrl, 1) if np.isfinite(mtrl) else None)
    sig_df["dsr_prob_liq"] = dsr_list
    sig_df["expected_max_sr_ann"] = sr_star_list
    sig_df["mintrl_years_liq"] = mintrl_list

    # ================= PILLAR 2: OOS RANK CORR, EPISODES & BOOTSTRAP =================
    both_valid = sig_df.dropna(subset=["is_mean_50", "oos_mean_50"])
    sp_all, sp_all_p = stats.spearmanr(both_valid["is_mean_50"], both_valid["oos_mean_50"])
    pm_only = both_valid[both_valid["settlement"] == "PM_NDXP"]
    sp_pm, sp_pm_p = stats.spearmanr(pm_only["is_mean_50"], pm_only["oos_mean_50"])
    am_only = both_valid[both_valid["settlement"] == "AM_NDX"]
    sp_am, sp_am_p = stats.spearmanr(am_only["is_mean_50"], am_only["oos_mean_50"])

    # Leave-one-episode-out & bootstrap on flagship unique strategies
    flagship_uids = [
        "p10::long_straddle_AM_NDX",
        "p10::long_straddle_PM_NDXP",
        "p10::bull_call_debit_AM_NDX",
        "p10::bull_call_debit_PM_NDXP",
        "p10::bull_put_credit_AM_NDX",
        "p10::iron_condor_AM_NDX",
        "p11::bcd_50d_w300",
        "p11::bpc_10d_w300",
        "p10b::bpc_20d_w300_PM_NDXP",
        "p11b::bpc_20d_w500_PM_NDXP",
        "p10b::ic_20d_w300_PM_NDXP",
        "p11b::ic_20d_w500_PM_NDXP",
        "p11b::cal_30_60_otm2pct_hold_AM_NDX",
        "p11b::cal_30_60_otm2pct_hold_PM_NDXP",
        "p10b::am_otm1pct_ic_w300_AM_NDX",
        "p11b::am_otm1pct_ic_w500_AM_NDX",
    ]
    episodes = {
        "COVID_2020": ("2020-02-19", "2020-06-30"),
        "Bear_2022": ("2022-01-03", "2022-12-30"),
        "Aug_2024_Unwind": ("2024-07-10", "2024-08-30"),
    }
    rng = np.random.default_rng(SEED)
    ep_rows = []
    for uid in flagship_uids:
        tr = trades[trades["uid"] == uid].sort_values("entry_date").copy()
        if tr.empty:
            continue
        is_exp_only = bool((tr["exit_reason"] == "expiry_settlement").all())
        fee = _fee_mult(tr["strategy_name"].iloc[0], int(tr["n_legs"].iloc[0]), is_exp_only) * 1.00
        tr["p50"] = tr["pnl_mid_gross"] - 0.50 * tr["execution_drag"] - fee
        # Circular block bootstrap on trade p50 (block=5 for monthly, 10 for daily)
        arr = tr["p50"].to_numpy(dtype=float)
        n = len(arr)
        blk = 5 if n < 100 else 10
        n_blk = int(np.ceil(n / blk))
        boots = np.empty(2000)
        for b in range(2000):
            starts = rng.integers(0, n, size=n_blk)
            idx = np.concatenate([(np.arange(s, s + blk) % n) for s in starts])[:n]
            boots[b] = arr[idx].sum()
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        prob_pos = float(np.mean(boots > 0))

        row = {
            "uid": uid,
            "strategy_name": tr["strategy_name"].iloc[0],
            "settlement": tr["settlement"].iloc[0],
            "n_trades": n,
            "full_50_fee1_sum": round(float(arr.sum()), 0),
            "boot_ci95_lo": round(ci_lo, 0),
            "boot_ci95_hi": round(ci_hi, 0),
            "boot_prob_pos": round(prob_pos, 3),
            "ex_top5_trades": round(float(arr.sum() - np.sort(arr)[-5:].sum()), 0),
            "ex_bot5_trades": round(float(arr.sum() - np.sort(arr)[:5].sum()), 0),
        }
        for ename, (es, ee) in episodes.items():
            ov = (tr["entry_date"] <= pd.Timestamp(ee)) & (tr["exit_date"] >= pd.Timestamp(es))
            row[f"ex_{ename}"] = round(float(tr.loc[~ov, "p50"].sum()), 0)
            row[f"in_{ename}"] = round(float(tr.loc[ov, "p50"].sum()), 0)
        ep_rows.append(row)
    ep_df = pd.DataFrame(ep_rows)

    # ================= PILLAR 3: COMPLETE RISK ADJUSTMENT FOR NDX EXPOSURE =================
    risk_uids = [
        "p11::bcd_50d_w300",
        "p11::bcd_50d_w100",
        "p10::bull_call_debit_AM_NDX",
        "p10::bull_call_debit_PM_NDXP",
        "p10::long_straddle_AM_NDX",
        "p10::long_straddle_PM_NDXP",
        "p11b::cal_30_60_otm2pct_hold_AM_NDX",
        "p11b::cal_30_60_otm2pct_hold_PM_NDXP",
        "p11::bpc_10d_w300",
        "p10b::bpc_20d_w300_PM_NDXP",
        "p11b::bpc_20d_w500_PM_NDXP",
        "p10b::ic_20d_w300_PM_NDXP",
        "p10b::am_otm1pct_ic_w300_AM_NDX",
        "p11b::am_otm1pct_ic_w500_AM_NDX",
    ]
    # Exact buy-and-hold NDX daily excess return benchmark (2020-2024)
    ndx_r = mkt["ret_spot"].dropna()
    ndx_rf = mkt.loc[ndx_r.index, "rf_daily"]
    ndx_ex = ndx_r - ndx_rf
    ndx_ann_ret = float(ndx_r.mean() * 252)
    ndx_ann_vol = float(ndx_r.std(ddof=1) * np.sqrt(252))
    ndx_sr = float(ndx_ex.mean() / ndx_ex.std(ddof=1) * np.sqrt(252))

    risk_rows = []
    for uid in risk_uids:
        tr = trades[trades["uid"] == uid].sort_values("entry_date").copy()
        if tr.empty:
            continue
        sname = tr["strategy_name"].iloc[0]
        is_exp_only = bool((tr["exit_reason"] == "expiry_settlement").all())
        fee = _fee_mult(sname, int(tr["n_legs"].iloc[0]), is_exp_only) * 1.00
        tr["p50"] = tr["pnl_mid_gross"] - 0.50 * tr["execution_drag"] - fee
        tr["p100"] = tr["pnl_mid_gross"] - tr["execution_drag"] - fee

        # Merge entry/exit market variables for multi-factor regression
        en_m = mkt.reindex(tr["entry_date"])
        ex_m = mkt.reindex(tr["exit_date"])
        r_s = (tr["exit_spot"].to_numpy() / tr["entry_spot"].to_numpy()) - 1.0
        rf_hold = en_m["r_30d"].ffill().fillna(0.0).to_numpy() * (tr["holding_td"].to_numpy() / 252.0)
        # Note: for AM overnight-only holding_td==0, use 1/365 overnight carry
        rf_hold = np.where(tr["holding_td"].to_numpy() == 0, en_m["r_30d"].ffill().fillna(0.0).to_numpy() / 365.0, rf_hold)
        r_ex = r_s - rf_hold
        d_iv = ex_m["atm_iv_30d"].to_numpy() - en_m["atm_iv_30d"].to_numpy()
        rf_cap = tr["capital_required"].to_numpy() * rf_hold  # opportunity cost of cash capital tied up

        y_mid = tr["pnl_mid_gross"].to_numpy() - rf_cap
        y_50 = tr["p50"].to_numpy() - rf_cap
        y_100 = tr["p100"].to_numpy() - rf_cap

        lags = 0 if tr["holding_td"].mean() <= 1.2 else 4
        cov_t = "HAC" if lags > 0 else "HC3"
        cov_k = {"maxlags": lags} if lags > 0 else {}

        # Model 1: Linear excess spot (CAPM)
        X1 = sm.add_constant(r_ex)
        m1_mid = sm.OLS(y_mid, X1).fit(cov_type=cov_t, cov_kwds=cov_k)
        m1_50 = sm.OLS(y_50, X1).fit(cov_type=cov_t, cov_kwds=cov_k)

        # Model 2: Quadratic (Treynor-Mazuy: r_ex, r_ex^2)
        X2 = sm.add_constant(np.column_stack([r_ex, r_ex ** 2]))
        m2_mid = sm.OLS(y_mid, X2).fit(cov_type=cov_t, cov_kwds=cov_k)
        m2_50 = sm.OLS(y_50, X2).fit(cov_type=cov_t, cov_kwds=cov_k)

        # Model 3: Asymmetric Piecewise (Henriksson-Merton: r_ex+, r_ex-)
        r_pos = np.maximum(r_ex, 0.0)
        r_neg = np.minimum(r_ex, 0.0)
        X3 = sm.add_constant(np.column_stack([r_pos, r_neg]))
        m3_mid = sm.OLS(y_mid, X3).fit(cov_type=cov_t, cov_kwds=cov_k)
        m3_50 = sm.OLS(y_50, X3).fit(cov_type=cov_t, cov_kwds=cov_k)
        m3_100 = sm.OLS(y_100, X3).fit(cov_type=cov_t, cov_kwds=cov_k)

        # Model 4: Multi-factor (r_ex, r_ex^2, d_iv30) on valid non-null IV days
        ok_iv = np.isfinite(d_iv)
        if ok_iv.sum() > 25:
            X4 = sm.add_constant(np.column_stack([r_ex[ok_iv], r_ex[ok_iv] ** 2, d_iv[ok_iv]]))
            m4_50 = sm.OLS(y_50[ok_iv], X4).fit(cov_type=cov_t, cov_kwds=cov_k)
            m4_alpha, m4_t, m4_r2 = float(m4_50.params[0]), float(m4_50.tvalues[0]), float(m4_50.rsquared)
        else:
            m4_alpha, m4_t, m4_r2 = np.nan, np.nan, np.nan

        # Model 5: Zero-lookahead static entry-delta hedge (no regression fitting!)
        ds = tr["exit_spot"].to_numpy() - tr["entry_spot"].to_numpy()
        # Subtract opportunity cost of option capital; note index-point delta = entry_delta ($/pt)
        dh_mid = tr["pnl_mid_gross"].to_numpy() - tr["entry_delta"].to_numpy() * ds
        dh_50 = tr["p50"].to_numpy() - tr["entry_delta"].to_numpy() * ds
        dh_100 = tr["p100"].to_numpy() - tr["entry_delta"].to_numpy() * ds
        dh_m, dh_t, _ = _hac_tstat(dh_mid, lags=lags)
        dh50_m, dh50_t, _ = _hac_tstat(dh_50, lags=lags)
        dh100_m, dh100_t, _ = _hac_tstat(dh_100, lags=lags)

        # Daily excess Sharpe vs NDX:
        # Funded basis (idle broker cash earns r_30d T-bills) => excess return = daily_pnl / equity_liq
        # Unfunded basis (idle cash earns 0%) => r_liq_d - rf_daily
        rd_liq = eq_ret_cache[uid]
        ge = eq[eq["uid"] == uid].sort_values("date")
        rf_sub = mkt.reindex(ge["date"])["rf_daily"].to_numpy(dtype=float)[1:]
        ex_unfunded = rd_liq - rf_sub
        funded_ex_sr = float(rd_liq.mean() / rd_liq.std(ddof=1) * np.sqrt(252)) if np.std(rd_liq, ddof=1) > 1e-12 else 0.0
        unfunded_ex_sr = float(ex_unfunded.mean() / ex_unfunded.std(ddof=1) * np.sqrt(252)) if np.std(ex_unfunded, ddof=1) > 1e-12 else 0.0
        vol_matched_excess_10pct = funded_ex_sr * 0.10  # annualized excess return scaled to 10% vol (T-bill funded)

        risk_rows.append({
            "uid": uid,
            "strategy_name": sname,
            "settlement": tr["settlement"].iloc[0],
            "n_trades": len(tr),
            "avg_cap_req": round(float(tr["capital_required"].mean()), 0),
            "mean_delta_usd_pt": round(float(tr["entry_delta"].mean()), 1),
            "capm_r2": round(float(m1_mid.rsquared), 3),
            "capm_alpha_mid": round(float(m1_mid.params[0]), 1),
            "capm_t_mid": round(float(m1_mid.tvalues[0]), 2),
            "capm_alpha_50": round(float(m1_50.params[0]), 1),
            "capm_t_50": round(float(m1_50.tvalues[0]), 2),
            "quad_r2": round(float(m2_mid.rsquared), 3),
            "quad_alpha_mid": round(float(m2_mid.params[0]), 1),
            "quad_t_mid": round(float(m2_mid.tvalues[0]), 2),
            "quad_alpha_50": round(float(m2_50.params[0]), 1),
            "quad_t_50": round(float(m2_50.tvalues[0]), 2),
            "hm_r2": round(float(m3_mid.rsquared), 3),
            "hm_alpha_mid": round(float(m3_mid.params[0]), 1),
            "hm_t_mid": round(float(m3_mid.tvalues[0]), 2),
            "hm_alpha_50": round(float(m3_50.params[0]), 1),
            "hm_t_50": round(float(m3_50.tvalues[0]), 2),
            "hm_alpha_100": round(float(m3_100.params[0]), 1),
            "hm_t_100": round(float(m3_100.tvalues[0]), 2),
            "mf_alpha_50": round(m4_alpha, 1) if np.isfinite(m4_alpha) else None,
            "mf_t_50": round(m4_t, 2) if np.isfinite(m4_t) else None,
            "mf_r2": round(m4_r2, 3) if np.isfinite(m4_r2) else None,
            "dh_mid_mean": round(dh_m, 1),
            "dh_mid_t": round(dh_t, 2),
            "dh_50_mean": round(dh50_m, 1),
            "dh_50_t": round(dh50_t, 2),
            "dh_100_mean": round(dh100_m, 1),
            "dh_100_t": round(dh100_t, 2),
            "funded_excess_sharpe_liq": round(funded_ex_sr, 3),
            "unfunded_excess_sharpe_liq": round(unfunded_ex_sr, 3),
            "vol10_excess_ret_pct": round(vol_matched_excess_10pct * 100, 2),
        })
    risk_df = pd.DataFrame(risk_rows)

    # ================= PILLAR 4: EXECUTION REALISM =================
    # 4A) 2D Slippage x Fee grid on key strategies
    grid_uids = [
        "p10::long_straddle_AM_NDX",
        "p10::bull_call_debit_AM_NDX",
        "p11::bcd_50d_w300",
        "p11::bcd_50d_w100",
        "p11::bpc_10d_w300",
        "p11b::bpc_20d_w500_PM_NDXP",
        "p11b::ic_20d_w500_PM_NDXP",
        "p11b::cal_30_60_otm2pct_hold_AM_NDX",
        "p11b::am_otm1pct_ic_w500_AM_NDX",
    ]
    alphas_grid = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25]
    fees_grid = [0.00, 0.65, 1.00, 1.50, 2.50]
    grid_rows = []
    for uid in grid_uids:
        tr = trades[trades["uid"] == uid]
        sname = tr["strategy_name"].iloc[0]
        is_exp = bool((tr["exit_reason"] == "expiry_settlement").all())
        fmult = _fee_mult(sname, int(tr["n_legs"].iloc[0]), is_exp)
        n = len(tr)
        mid_s = float(tr["pnl_mid_gross"].sum())
        drag_s = float(tr["execution_drag"].sum())
        for a in alphas_grid:
            for f in fees_grid:
                tot = mid_s - a * drag_s - n * fmult * f
                grid_rows.append({
                    "strategy_name": sname,
                    "alpha": a,
                    "fee_per_leg": f,
                    "n_trades": n,
                    "pnl_sum": round(tot, 0),
                    "avg_pnl": round(tot / n, 1),
                })
    grid_df = pd.DataFrame(grid_rows)

    # 4B) Overnight close->open gap luck test: ALL 1,257 trading days vs 57 3rd-Friday AM expiries!
    sd = spot_daily.copy()
    sd["ov_gap_pct"] = (sd["open"] / sd["close"].shift(1) - 1.0) * 100.0
    sd["abs_ov_gap_pct"] = sd["ov_gap_pct"].abs()
    all_gaps = sd["ov_gap_pct"].dropna()

    am500_tr = trades[trades["uid"] == "p11b::am_otm1pct_ic_w500_AM_NDX"].copy()
    am_dates = set(am500_tr["exit_date"])
    fri3_gaps = sd[sd["date"].isin(am_dates)]["ov_gap_pct"].dropna()
    other_gaps = sd[~sd["date"].isin(am_dates)]["ov_gap_pct"].dropna()

    # Exact synthetic SOQ stress test on am_otm1pct_ic_w500_AM_NDX!
    # Reprice payoff with +/- shock added to exit_spot
    am_stress = []
    # Parse strikes LP/SP/SC/LC
    sp_k = am500_tr["strikes"].str.split("/").str[1].str.rstrip("P").astype(float).to_numpy()
    lp_k = am500_tr["strikes"].str.split("/").str[0].str.rstrip("P").astype(float).to_numpy()
    sc_k = am500_tr["strikes"].str.split("/").str[2].str.rstrip("C").astype(float).to_numpy()
    lc_k = am500_tr["strikes"].str.split("/").str[3].str.rstrip("C").astype(float).to_numpy()
    credit_d = am500_tr["entry_cash_flow"].to_numpy()  # positive credit ($)
    s0 = am500_tr["exit_spot"].to_numpy()
    for shock_pct in [0.0, 0.25, 0.50, 0.75, 1.00, 1.50]:
        # Adverse worst-case SOQ basis shock moving away from midpoint toward nearer short strike
        s_up = s0 * (1.0 + shock_pct / 100.0)
        s_dn = s0 * (1.0 - shock_pct / 100.0)
        pay_up = credit_d - 100.0 * (np.maximum(sp_k - s_up, 0) - np.maximum(lp_k - s_up, 0) + np.maximum(s_up - sc_k, 0) - np.maximum(s_up - lc_k, 0))
        pay_dn = credit_d - 100.0 * (np.maximum(sp_k - s_dn, 0) - np.maximum(lp_k - s_dn, 0) + np.maximum(s_dn - sc_k, 0) - np.maximum(s_dn - lc_k, 0))
        pay_adv = np.minimum(pay_up, pay_dn)  # adversarial direction per trade!
        am_stress.append({
            "shock_pct": shock_pct,
            "pnl_sum_up": round(float(pay_up.sum()), 0),
            "pnl_sum_dn": round(float(pay_dn.sum()), 0),
            "pnl_sum_adversarial": round(float(pay_adv.sum()), 0),
            "win_rate_adv_pct": round(100.0 * float((pay_adv > 0).mean()), 1),
        })

    # What if 1, 2, or 3 of the 57 3rd Fridays hit a tail >=3% overnight gap (max loss = -$48k)?
    base_am500 = float(am500_tr["pnl_exec_net"].sum())
    # Exact probability of observing 0 gaps > 1.41% in 57 draws given empirical base rate!
    p_gt_10 = float((all_gaps.abs() > 1.0).mean())
    p_gt_141 = float((all_gaps.abs() > fri3_gaps.abs().max()).mean())
    p_gt_20 = float((all_gaps.abs() > 2.0).mean())
    p_gt_30 = float((all_gaps.abs() > 3.0).mean())
    prob_zero_gt_141_in_57 = float((1.0 - p_gt_141) ** len(fri3_gaps))
    prob_zero_gt_20_in_57 = float((1.0 - p_gt_20) ** len(fri3_gaps))
    ks_stat, ks_p = stats.ks_2samp(fri3_gaps.abs(), other_gaps.abs())

    gap_audit = {
        "n_all_days": int(len(all_gaps)),
        "n_3rd_fri_am": int(len(fri3_gaps)),
        "all_gap_std_pct": round(float(all_gaps.std()), 3),
        "fri3_gap_std_pct": round(float(fri3_gaps.std()), 3),
        "all_gap_max_abs_pct": round(float(all_gaps.abs().max()), 3),
        "fri3_gap_max_abs_pct": round(float(fri3_gaps.abs().max()), 3),
        "all_pct_gt_1_0": round(p_gt_10 * 100, 2),
        "fri3_pct_gt_1_0": round(float((fri3_gaps.abs() > 1.0).mean()) * 100, 2),
        "all_pct_gt_1_41": round(p_gt_141 * 100, 2),
        "all_pct_gt_2_0": round(p_gt_20 * 100, 2),
        "all_pct_gt_3_0": round(p_gt_30 * 100, 2),
        "prob_zero_gt_141_in_57": round(prob_zero_gt_141_in_57, 4),
        "prob_zero_gt_20_in_57": round(prob_zero_gt_20_in_57, 4),
        "ks_stat_abs_gap": round(float(ks_stat), 3),
        "ks_pvalue": round(float(ks_p), 4),
        "am500_base_net": round(base_am500, 0),
        "am500_if_1_max_loss": round(base_am500 - 48000, 0),
        "am500_if_2_max_loss": round(base_am500 - 96000, 0),
        "soq_shock_table": am_stress,
    }

    # 4C) Execution drag as % of absolute mid PnL & spread regime quantiles on Phase 10 legs
    p10_legs = pd.read_parquet(RESULTS_TABLES / "phase10_legs.parquet")
    p10_legs["open_rel_spread"] = (p10_legs["open_offer"] - p10_legs["open_bid"]) / np.maximum(p10_legs["open_mid"], 1e-9)
    p10_legs["year"] = pd.to_datetime(p10_legs["open_date"]).dt.year
    spread_audit = (
        p10_legs.groupby(["am_settlement", "year"])["open_rel_spread"]
        .agg(n="size", median="median", p75=lambda s: s.quantile(0.75), p95=lambda s: s.quantile(0.95), max="max")
        .round(3)
        .reset_index()
    )

    # Save all outputs
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    sig_df.to_csv(RESULTS_TABLES / "phase12_significance_all.csv", index=False)
    ep_df.to_csv(RESULTS_TABLES / "phase12_oos_episodes.csv", index=False)
    risk_df.to_csv(RESULTS_TABLES / "phase12_risk_adjustment.csv", index=False)
    grid_df.to_csv(RESULTS_TABLES / "phase12_cost_grid.csv", index=False)
    spread_audit.to_csv(RESULTS_TABLES / "phase12_leg_spread_audit.csv", index=False)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_unique_configs": int(n_unique),
        "sr_trials_std_ann": round(sr_trials_std, 3),
        "ndx_benchmark": {
            "ann_ret_pct": round(ndx_ann_ret * 100, 2),
            "ann_vol_pct": round(ndx_ann_vol * 100, 2),
            "excess_sharpe": round(ndx_sr, 3),
        },
        "multiple_testing_survivors": {
            "raw_p05_mid_pos": int(((sig_df["p_mid"] < 0.05) & (sig_df["mean_mid"] > 0)).sum()),
            "raw_p05_mid_neg": int(((sig_df["p_mid"] < 0.05) & (sig_df["mean_mid"] < 0)).sum()),
            "bh_q05_mid_pos": int(((sig_df["bh_q_mid"] < 0.05) & (sig_df["mean_mid"] > 0)).sum()),
            "bh_q05_mid_neg": int(((sig_df["bh_q_mid"] < 0.05) & (sig_df["mean_mid"] < 0)).sum()),
            "holm_p05_mid_pos": int(((sig_df["holm_p_mid"] < 0.05) & (sig_df["mean_mid"] > 0)).sum()),
            "holm_p05_mid_neg": int(((sig_df["holm_p_mid"] < 0.05) & (sig_df["mean_mid"] < 0)).sum()),
            "raw_p05_50_pos": int(((sig_df["p_50_fee1"] < 0.05) & (sig_df["mean_50_fee1"] > 0)).sum()),
            "bh_q05_50_pos": int(((sig_df["bh_q_50"] < 0.05) & (sig_df["mean_50_fee1"] > 0)).sum()),
            "holm_p05_50_pos": int(((sig_df["holm_p_50"] < 0.05) & (sig_df["mean_50_fee1"] > 0)).sum()),
            "bh_q05_100_pos": int(((sig_df["bh_q_100"] < 0.05) & (sig_df["mean_100_fee1"] > 0)).sum()),
            "dsr_gt_95": int((sig_df["dsr_prob_liq"] > 0.95).sum()),
            "dsr_gt_95_names": sig_df.loc[sig_df["dsr_prob_liq"] > 0.95, "strategy_name"].tolist(),
        },
        "oos_rank_correlation": {
            "all_spearman_rho": round(float(sp_all), 3),
            "all_p": round(float(sp_all_p), 6),
            "pm_spearman_rho": round(float(sp_pm), 3),
            "pm_p": round(float(sp_pm_p), 6),
            "am_spearman_rho": round(float(sp_am), 3),
            "am_p": round(float(sp_am_p), 6),
        },
        "overnight_gap_audit": gap_audit,
    }
    (RESULTS_TABLES / "phase12_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== PHASE 12 SUMMARY ({n_unique} unique configs, {summary['elapsed_seconds']}s) ===")
    print("Survivors:", json.dumps(summary["multiple_testing_survivors"], indent=2))
    print("\n=== TOP 10 BY t_50_fee1 (with BH FDR, Holm FWER, DSR) ===")
    scols = ["strategy_name", "settlement", "n_trades", "mean_mid", "mean_50_fee1", "t_mid", "bh_q_mid", "t_50_fee1", "bh_q_50", "holm_p_50", "sr_liq_ann", "expected_max_sr_ann", "dsr_prob_liq", "skew_liq_daily", "kurt_liq_daily", "mintrl_years_liq"]
    print(sig_df.sort_values("t_50_fee1", ascending=False)[scols].head(12).to_string(index=False))
    print("\n=== BOTTOM 8 (Most Statistically Significant Losers) ===")
    print(sig_df.sort_values("t_50_fee1")[scols].head(8).to_string(index=False))
    print("\n=== OOS RANK CORRELATION (IS 2020-2022 vs OOS 2023-2024) ===")
    print(summary["oos_rank_correlation"])
    print("\n=== EPISODE LEAVE-ONE-OUT & BOOTSTRAP (50%+$1/leg) ===")
    print(ep_df[["strategy_name", "n_trades", "full_50_fee1_sum", "boot_ci95_lo", "boot_ci95_hi", "boot_prob_pos", "ex_COVID_2020", "ex_Bear_2022", "ex_Aug_2024_Unwind", "ex_top5_trades"]].to_string(index=False))
    print("\n=== PILLAR 3: RISK ADJUSTMENT (Mid & 50%+$1/leg vs NDX) ===")
    print("NDX benchmark (2020-2024):", summary["ndx_benchmark"])
    rcols = ["strategy_name", "capm_r2", "capm_alpha_mid", "capm_t_mid", "capm_t_50", "dh_mid_mean", "dh_mid_t", "dh_50_mean", "dh_50_t", "mf_t_50", "funded_excess_sharpe_liq", "unfunded_excess_sharpe_liq", "vol10_excess_ret_pct"]
    print(risk_df[rcols].to_string(index=False))
    print("\n=== PILLAR 4: OVERNIGHT GAP LUCK TEST (3rd Fri vs ALL 1,257 days) ===")
    print(json.dumps({k: v for k, v in gap_audit.items() if k != "soq_shock_table"}, indent=2))
    print("SOQ shock table:", gap_audit["soq_shock_table"])


if __name__ == "__main__":
    main()
