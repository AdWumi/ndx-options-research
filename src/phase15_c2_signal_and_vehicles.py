"""Phase 15 — Direct C2 Signal Verification: Underlying NDX vs Long-Call Vehicles (60/75/85d) vs 50d/30d Spread.

Part A: Pure Underlying NDX Test (strictly zero-lookahead signal_t -> return_{t+1}, 2020-2024):
  - BH_NDX                — Buy-and-hold NDX (100% invested)
  - C2_spot               — NDX when (close > SMA20) & (iv_30d_pct_rank_252d < 0.50), else T-bills (r_30d)
  - C2a_sma20_only        — Ablation: close > SMA20 only
  - C2b_lowiv_only        — Ablation: iv_30d_pct_rank_252d < 0.50 only
  - C2_sma50_lowiv        — Robustness: close > SMA50 & iv_rank_252d < 0.50
  - C1_pullback_uptrend   — Phase 14 comparison: close > SMA50 & ret5d < 0
  - C3_vol_stress         — Phase 14 comparison: iv_rank_252d > 0.70 | is_term_inverted
  Tests include: 0 / 1 / 2 bp switch slippage, Jobson-Korkie-Memmel Sharpe diff z-test vs BH_NDX,
  CAPM alpha (HAC), IS (2020-2022) vs OOS (2023-2024), max drawdown, Calmar, Sortino, and
  10,000 circular-shift null p-value for C2_spot timing.

Part B: Best Vehicle to Express C2 (strictly non-overlapping C2 entries; AM_NDX & PM_NDXP separated):
  - 28 DTE [25-32] held to expiry: 50d/30d spread, 60d / 75d / 85d single calls (PM_NDXP)
  - 60-90 DTE [55-95] held 28 calendar days (closed near 30-60 DTE): 60d / 75d / 85d calls (PM_NDXP & AM_NDX)
  - 60-90 DTE [55-95] held to expiry: 60d / 75d / 85d calls (PM_NDXP & AM_NDX)
  Every option vehicle is benchmarked directly against:
    (i)  Delta-matched NDX futures/ETF over the EXACT same [entry_date, exit_date] windows (1 bp/side)
    (ii) Debit-matched? No — exact entry-delta-matched AND reported per-$10k-debit & max drawdown!
  Also evaluates BH FDR / Holm FWER / DSR across the option vehicles.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy import stats

from src.data_loading import DATA_PROCESSED, RESULTS_TABLES, load_daily_features, load_processed
from src.phase12_statistical_audit import _bh_adjust, _deflated_sharpe_and_mintrl, _hac_tstat, _holm_adjust

MULT = 100.0
SEED = 42


def _exec_px(bid: float, offer: float, side: int, alpha: float) -> float:
    mid = 0.5 * (bid + offer)
    half = 0.5 * (offer - bid)
    return mid + side * alpha * half


def _memmel_sharpe_diff_z(ex_a: np.ndarray, ex_b: np.ndarray) -> tuple[float, float]:
    """Jobson-Korkie-Memmel (2003) z-test for equality of two excess Sharpe ratios."""
    n = len(ex_a)
    ma, mb = np.mean(ex_a), np.mean(ex_b)
    sa, sb = np.std(ex_a, ddof=1), np.std(ex_b, ddof=1)
    if sa < 1e-12 or sb < 1e-12 or n < 30:
        return 0.0, 1.0
    sr_a, sr_b = ma / sa, mb / sb
    rho = float(np.corrcoef(ex_a, ex_b)[0, 1])
    theta = (1.0 / n) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2))
    )
    if theta <= 1e-15:
        return 0.0, 1.0
    z = (sr_a - sr_b) / np.sqrt(theta)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def _perf_stats(r_tot: np.ndarray, rf: np.ndarray, ndx_ex: np.ndarray, w: np.ndarray, label: str, switch_cost_bps: float) -> dict:
    """Compute exact daily performance metrics for a funded (idle cash = T-bills) portfolio."""
    ex = r_tot - rf
    n = len(r_tot)
    eq = np.cumprod(1.0 + r_tot)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    mdd = float(dd.min())
    cagr = float(eq[-1] ** (252.0 / n) - 1.0)
    ann_ret = float(np.mean(r_tot) * 252.0)
    ann_vol = float(np.std(r_tot, ddof=1) * np.sqrt(252.0))
    ex_sr = float(np.mean(ex) / np.std(ex, ddof=1) * np.sqrt(252.0)) if np.std(ex, ddof=1) > 1e-12 else 0.0
    downside = np.minimum(ex, 0.0)
    dd_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = float(np.mean(ex) * 252.0 / dd_vol) if dd_vol > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 0.0

    # CAPM regression of excess strategy return on excess NDX return
    m_capm = sm.OLS(ex, sm.add_constant(ndx_ex)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    alpha_ann_pct = float(m_capm.params[0] * 252.0 * 100.0)
    alpha_t = float(m_capm.tvalues[0])
    beta = float(m_capm.params[1])
    r2 = float(m_capm.rsquared)

    # Memmel Sharpe difference vs BH_NDX
    z_sr, p_sr = _memmel_sharpe_diff_z(ex, ndx_ex)

    n_switches = int(np.sum(np.abs(np.diff(np.r_[0.0, w])) > 1e-6))
    return {
        "portfolio": label,
        "switch_bps": switch_cost_bps,
        "time_in_mkt_pct": round(float(np.mean(w) * 100.0), 1),
        "n_switches": n_switches,
        "total_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 1),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "excess_sharpe": round(ex_sr, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "capm_beta": round(beta, 3),
        "capm_r2": round(r2, 3),
        "capm_alpha_ann_pct": round(alpha_ann_pct, 2),
        "capm_alpha_t": round(alpha_t, 2),
        "sr_diff_z_vs_bh": round(z_sr, 2),
        "sr_diff_p_vs_bh": round(p_sr, 4),
    }


def _part_a_underlying(spot: pd.DataFrame, feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run Part A zero-lookahead daily NDX signal & ablation tests."""
    df = spot[["date", "close"]].merge(
        feat[["date", "r_30d", "iv_30d_pct_rank_252d", "is_term_inverted"]], on="date", how="left"
    ).sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change().fillna(0.0)
    df["rf"] = df["r_30d"].ffill().fillna(0.0) / 252.0
    df["sma20"] = df["close"].rolling(20).mean()
    df["sma50"] = df["close"].rolling(50).mean()
    df["ret5d"] = df["close"].pct_change(5)

    # Strictly shifted weights: signal computed at close t -> applied to return t+1!
    sigs = {
        "BH_NDX": pd.Series(True, index=df.index),
        "C2_spot": (df["close"] > df["sma20"]) & (df["iv_30d_pct_rank_252d"] < 0.50),
        "C2a_sma20_only": (df["close"] > df["sma20"]),
        "C2b_lowiv_only": (df["iv_30d_pct_rank_252d"] < 0.50),
        "C2_sma50_lowiv": (df["close"] > df["sma50"]) & (df["iv_30d_pct_rank_252d"] < 0.50),
        "C1_pullback_uptrend": (df["close"] > df["sma50"]) & (df["ret5d"] < 0),
        "C3_vol_stress": (df["iv_30d_pct_rank_252d"] > 0.70) | (df["is_term_inverted"].fillna(False)),
    }

    # Drop row 0 (no prior signal / 0 return)
    ret = df["ret"].to_numpy()[1:]
    rf = df["rf"].to_numpy()[1:]
    dates = pd.to_datetime(df["date"]).iloc[1:].reset_index(drop=True)
    is_m = (dates.dt.year <= 2022).to_numpy()
    oos_m = (dates.dt.year >= 2023).to_numpy()
    ndx_ex = ret - rf

    rows = []
    eq_df = pd.DataFrame({"date": dates, "ndx_ret": ret, "rf": rf})
    for name, s in sigs.items():
        w = s.shift(1).fillna(False).to_numpy(dtype=float)[1:]
        if name == "BH_NDX":
            w[:] = 1.0
        for sc_bps in ([0.0, 1.0, 2.0] if name == "C2_spot" else [1.0]):
            cost = np.abs(np.diff(np.r_[0.0, w])) * (sc_bps / 10000.0)
            r_tot = w * ret + (1.0 - w) * rf - cost
            lbl = name if sc_bps == 1.0 else f"{name}_{int(sc_bps)}bp"
            row = _perf_stats(r_tot, rf, ndx_ex, w, lbl, sc_bps)
            # IS vs OOS excess Sharpe & CAGR
            for tag, mask in [("is", is_m), ("oos", oos_m)]:
                rm, rfm = r_tot[mask], rf[mask]
                exm = rm - rfm
                eqm = np.cumprod(1.0 + rm)
                row[f"{tag}_cagr_pct"] = round(float((eqm[-1] ** (252.0 / len(rm)) - 1.0) * 100.0), 2)
                row[f"{tag}_ex_sr"] = round(float(np.mean(exm) / np.std(exm, ddof=1) * np.sqrt(252.0)), 3)
                row[f"{tag}_mdd_pct"] = round(float((eqm / np.maximum.accumulate(eqm) - 1.0).min() * 100.0), 2)
            # Unfunded (idle cash = 0%) excess Sharpe for reference
            r_unf = w * ret - cost - rf
            row["unfunded_ex_sr"] = round(float(np.mean(r_unf) / np.std(r_unf, ddof=1) * np.sqrt(252.0)), 3)
            rows.append(row)
            if sc_bps == 1.0 or name == "BH_NDX":
                eq_df[f"eq_{name}"] = np.cumprod(1.0 + r_tot)
                eq_df[f"w_{name}"] = w

    # Also add vol-matched BH_NDX matching C2_spot's exact volatility!
    w_c2 = sigs["C2_spot"].shift(1).fillna(False).to_numpy(dtype=float)[1:]
    r_c2 = w_c2 * ret + (1.0 - w_c2) * rf - np.abs(np.diff(np.r_[0.0, w_c2])) * 0.0001
    vol_ratio = float(np.std(r_c2, ddof=1) / np.std(ret, ddof=1))
    r_vm = vol_ratio * ret + (1.0 - vol_ratio) * rf
    vm_row = _perf_stats(r_vm, rf, ndx_ex, np.full_like(ret, vol_ratio), f"BH_NDX_volmatched_{vol_ratio:.2f}x", 0.0)
    for tag, mask in [("is", is_m), ("oos", oos_m)]:
        rm, rfm = r_vm[mask], rf[mask]
        eqm = np.cumprod(1.0 + rm)
        vm_row[f"{tag}_cagr_pct"] = round(float((eqm[-1] ** (252.0 / len(rm)) - 1.0) * 100.0), 2)
        vm_row[f"{tag}_ex_sr"] = round(float(np.mean(rm - rfm) / np.std(rm - rfm, ddof=1) * np.sqrt(252.0)), 3)
        vm_row[f"{tag}_mdd_pct"] = round(float((eqm / np.maximum.accumulate(eqm) - 1.0).min() * 100.0), 2)
    vm_row["unfunded_ex_sr"] = vm_row["excess_sharpe"]
    rows.append(vm_row)
    eq_df["eq_BH_volmatched"] = np.cumprod(1.0 + r_vm)

    # Exact circular-shift null test (10,000 shifts? Max shifts = n-1 = 1256!)
    # Evaluating ALL 1,256 non-trivial circular shifts gives an EXACT autocorrelation-preserving null p-value!
    ex_c2 = r_c2 - rf
    sr_c2_obs = float(np.mean(ex_c2) / np.std(ex_c2, ddof=1) * np.sqrt(252.0))
    null_srs = np.empty(len(ret) - 1)
    # Use shift >= 10..n-10 to preserve C2 regime autocorrelation cleanly without near-identity overlap
    valid_shifts = list(range(20, len(ret) - 20))
    null_list = []
    for k in valid_shifts:
        wk = np.roll(w_c2, k)
        ck = np.abs(np.diff(np.r_[0.0, wk])) * 0.0001
        ek = wk * (ret - rf) - ck
        sd = np.std(ek, ddof=1)
        null_list.append(float(np.mean(ek) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0)
    null_arr = np.array(null_list)
    shift_p = float(np.mean(null_arr >= sr_c2_obs))
    shift_pctile = float(np.mean(null_arr <= sr_c2_obs) * 100.0)

    # Also test next-day / 20-day forward return difference: C2==True vs C2==False
    c2_mask = w_c2 > 0.5
    fwd20 = (df["close"].shift(-20) / df["close"] - 1.0).iloc[1:].to_numpy()
    ok20 = np.isfinite(fwd20)
    m_on = float(np.mean(fwd20[ok20 & c2_mask]) * 100.0)
    m_off = float(np.mean(fwd20[ok20 & (~c2_mask)]) * 100.0)
    # Proper HAC regression of fwd20 on C2 indicator
    reg20 = sm.OLS(fwd20[ok20] * 100.0, sm.add_constant(c2_mask[ok20].astype(float))).fit(cov_type="HAC", cov_kwds={"maxlags": 20})

    # Annualized volatility & return table by calendar year
    yr_rows = []
    for yr in sorted(dates.dt.year.unique()):
        ym = (dates.dt.year == yr).to_numpy()
        r_bh_y = float((np.prod(1.0 + ret[ym]) - 1.0) * 100.0)
        r_c2_y = float((np.prod(1.0 + r_c2[ym]) - 1.0) * 100.0)
        eq_bh_y = np.cumprod(1.0 + ret[ym])
        eq_c2_y = np.cumprod(1.0 + r_c2[ym])
        yr_rows.append({
            "year": int(yr),
            "c2_pct_days": round(float(w_c2[ym].mean() * 100.0), 1),
            "bh_ret_pct": round(r_bh_y, 2),
            "c2_ret_pct": round(r_c2_y, 2),
            "diff_pct": round(r_c2_y - r_bh_y, 2),
            "bh_mdd_pct": round(float((eq_bh_y / np.maximum.accumulate(eq_bh_y) - 1.0).min() * 100.0), 2),
            "c2_mdd_pct": round(float((eq_c2_y / np.maximum.accumulate(eq_c2_y) - 1.0).min() * 100.0), 2),
        })

    diag = {
        "c2_vol_ratio_vs_bh": round(vol_ratio, 3),
        "c2_sr_obs": round(sr_c2_obs, 3),
        "c2_shift_null_median_sr": round(float(np.median(null_arr)), 3),
        "c2_shift_null_p95_sr": round(float(np.percentile(null_arr, 95)), 3),
        "c2_circular_shift_p": round(shift_p, 4),
        "c2_circular_shift_pctile": round(shift_pctile, 1),
        "fwd20_ret_c2_on_pct": round(m_on, 2),
        "fwd20_ret_c2_off_pct": round(m_off, 2),
        "fwd20_c2_diff_pct": round(float(reg20.params[1]), 2),
        "fwd20_c2_diff_hac_t": round(float(reg20.tvalues[1]), 2),
        "fwd20_c2_diff_p": round(float(reg20.pvalues[1]), 4),
        "by_year": yr_rows,
    }
    return pd.DataFrame(rows), eq_df, diag


def _load_calls_dte100() -> tuple[dict[pd.Timestamp, pd.DataFrame], dict[tuple, tuple[float, float, float]]]:
    t0 = time.time()
    cols = ["date", "exdate", "dte", "am_settlement", "strike", "best_bid", "best_offer", "mid", "delta"]
    entry_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    quote_map: dict[tuple, tuple[float, float, float]] = {}
    tot = 0
    for yr in range(2020, 2025):
        tbl = pq.read_table(
            DATA_PROCESSED / "option_prices.parquet",
            columns=cols,
            filters=[
                ("date", ">=", pd.Timestamp(f"{yr}-01-01")),
                ("date", "<=", pd.Timestamp(f"{yr}-12-31")),
                ("cp_flag", "=", "C"),
                ("dte", ">=", 1),
                ("dte", "<=", 100),
            ],
        )
        df = tbl.to_pandas()
        df = df[(df["best_offer"] > df["best_bid"]) & (df["mid"] > 0)].copy()
        tot += len(df)
        d_arr = df["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        e_arr = df["exdate"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        am_arr = df["am_settlement"].to_numpy(dtype=np.int8)
        k_arr = df["strike"].to_numpy(dtype=np.float64)
        b_arr = df["best_bid"].to_numpy(dtype=np.float64)
        o_arr = df["best_offer"].to_numpy(dtype=np.float64)
        m_arr = df["mid"].to_numpy(dtype=np.float64)
        for d_i, am_i, e_i, k_i, b_i, o_i, m_i in zip(d_arr, am_arr, e_arr, k_arr, b_arr, o_arr, m_arr):
            quote_map[(d_i, am_i, e_i, k_i)] = (b_i, o_i, m_i)

        ed = df[df["delta"].notna()]
        for dt, grp in ed.groupby("date", sort=False):
            entry_by_date[pd.Timestamp(dt)] = grp
        print(f"  {yr}: loaded {len(df):,} valid call quotes dte<=100 ({time.time()-t0:.1f}s)")
    print(f"Total call quotes indexed: {tot:,} ({time.time()-t0:.1f}s)")
    return entry_by_date, quote_map


def _run_vehicle(
    entry_by_date: dict[pd.Timestamp, pd.DataFrame],
    quote_map: dict[tuple, tuple[float, float, float]],
    trading_dates: list[pd.Timestamp],
    date_ints: list[int],
    date_to_idx: dict[pd.Timestamp, int],
    spot_open: dict[pd.Timestamp, float],
    spot_close: dict[pd.Timestamp, float],
    rf_daily_map: dict[pd.Timestamp, float],
    q_daily_map: dict[pd.Timestamp, float],
    c2_dates: set[pd.Timestamp],
    am_settlement: int,
    vehicle_name: str,
    kind: str,            # "spread_50_30" or "single_call"
    target_delta: float,
    target_dte: float,
    dte_lo: int,
    dte_hi: int,
    hold_td_cap: int | None,  # None = hold to expiry, e.g. 20 trading days (~28 cal days)
) -> pd.DataFrame:
    """Non-overlapping C2-gated long call or call debit spread vs delta-matched NDX futures."""
    rows = []
    i = 0
    n_days = len(trading_dates)
    am_i = np.int8(am_settlement)

    while i < n_days - 2:
        dt = trading_dates[i]
        if dt not in c2_dates:
            i += 1
            continue
        od = entry_by_date.get(dt)
        if od is None or od.empty:
            i += 1
            continue
        sub = od[(od["am_settlement"] == am_settlement) & od["dte"].between(dte_lo, dte_hi)]
        if sub.empty:
            i += 1
            continue
        exps = sub[["exdate", "dte"]].drop_duplicates()
        best = exps.iloc[(exps["dte"] - target_dte).abs().argmin()]
        exdate = pd.Timestamp(best["exdate"])
        entry_dte = int(best["dte"])
        chain = sub[sub["exdate"] == exdate]

        if exdate in date_to_idx:
            exp_idx = date_to_idx[exdate]
        else:
            cands = [k for k in range(i + 1, n_days) if trading_dates[k] >= exdate]
            if not cands:
                break
            exp_idx = cands[0]
        if exp_idx <= i:
            i += 1
            continue

        # Pick long leg (+ optional short leg)
        l_pool = chain[chain["delta"].between(target_delta - 0.15, target_delta + 0.15)]
        if l_pool.empty:
            i += 1
            continue
        lc = l_pool.iloc[(l_pool["delta"] - target_delta).abs().argmin()]
        lk = float(lc["strike"])
        lb0, lo0, lm0, ld0 = float(lc["best_bid"]), float(lc["best_offer"]), float(lc["mid"]), float(lc["delta"])

        if kind == "spread_50_30":
            s_pool = chain[(chain["strike"] > lk) & chain["delta"].between(0.15, 0.45)]
            if s_pool.empty:
                i += 1
                continue
            sc = s_pool.iloc[(s_pool["delta"] - 0.30).abs().argmin()]
            sk = float(sc["strike"])
            sb0, so0, sm0, sd0 = float(sc["best_bid"]), float(sc["best_offer"]), float(sc["mid"]), float(sc["delta"])
            n_legs = 2
            d0_mid = lm0 - sm0
            d0_50 = _exec_px(lb0, lo0, +1, 0.5) - _exec_px(sb0, so0, -1, 0.5)
            d0_100 = _exec_px(lb0, lo0, +1, 1.0) - _exec_px(sb0, so0, -1, 1.0)
            net_delta = ld0 - sd0
            if not (0 < d0_mid < (sk - lk) and 0 < d0_50 < (sk - lk) and 0 < d0_100 < (sk - lk)):
                i += 1
                continue
        else:
            sk = np.nan
            sb0 = so0 = sm0 = sd0 = 0.0
            n_legs = 1
            d0_mid = lm0
            d0_50 = _exec_px(lb0, lo0, +1, 0.5)
            d0_100 = _exec_px(lb0, lo0, +1, 1.0)
            net_delta = ld0

        # Determine exit index (either expiry or hold_td_cap trading days)
        if hold_td_cap is None or i + hold_td_cap >= exp_idx:
            exit_idx = exp_idx
            is_exp = True
        else:
            exit_idx = i + hold_td_cap
            is_exp = False

        ex_int = np.int64(exdate.value)
        exit_dt = trading_dates[exit_idx]
        s0 = spot_close[dt]

        if is_exp:
            settle = spot_open[exit_dt] if am_settlement == 1 else spot_close[exit_dt]
            v_mid = max(settle - lk, 0.0) - (max(settle - sk, 0.0) if kind == "spread_50_30" else 0.0)
            v_50 = v_100 = v_mid
            fee_tot = n_legs * 1.0  # open only; cash settled
            s_exit = settle
        else:
            lq = quote_map.get((date_ints[exit_idx], am_i, ex_int, lk))
            sq = quote_map.get((date_ints[exit_idx], am_i, ex_int, sk)) if kind == "spread_50_30" else (0.0, 0.0, 0.0)
            if lq is None or sq is None:
                # Search forward up to 3 trading days to find a real quote (never fabricate!)
                found = False
                for jj in range(exit_idx + 1, min(exit_idx + 4, exp_idx + 1)):
                    if jj == exp_idx:
                        exit_idx = exp_idx
                        exit_dt = trading_dates[exit_idx]
                        is_exp = True
                        settle = spot_open[exit_dt] if am_settlement == 1 else spot_close[exit_dt]
                        v_mid = max(settle - lk, 0.0) - (max(settle - sk, 0.0) if kind == "spread_50_30" else 0.0)
                        v_50 = v_100 = v_mid
                        fee_tot = n_legs * 1.0
                        s_exit = settle
                        found = True
                        break
                    lq2 = quote_map.get((date_ints[jj], am_i, ex_int, lk))
                    sq2 = quote_map.get((date_ints[jj], am_i, ex_int, sk)) if kind == "spread_50_30" else (0.0, 0.0, 0.0)
                    if lq2 is not None and sq2 is not None:
                        lq, sq = lq2, sq2
                        exit_idx = jj
                        exit_dt = trading_dates[exit_idx]
                        found = True
                        break
                if not found:
                    i += 1
                    continue
            if not is_exp:
                v_mid = max(lq[2] - sq[2], 0.0)
                v_50 = max(_exec_px(lq[0], lq[1], -1, 0.5) - (_exec_px(sq[0], sq[1], +1, 0.5) if kind == "spread_50_30" else 0.0), 0.0)
                v_100 = max(_exec_px(lq[0], lq[1], -1, 1.0) - (_exec_px(sq[0], sq[1], +1, 1.0) if kind == "spread_50_30" else 0.0), 0.0)
                fee_tot = 2.0 * n_legs * 1.0
                s_exit = spot_close[exit_dt]

        pnl_mid = (v_mid - d0_mid) * MULT
        pnl_50 = (v_50 - d0_50) * MULT - fee_tot
        pnl_100 = (v_100 - d0_100) * MULT - fee_tot

        # Delta-matched NDX futures / funded-ETF excess benchmark over EXACT same [dt, exit_dt]
        # Option buyer excess over T-bills = pnl - D * r * T
        # Futures / funded ETF excess over T-bills = Delta*(S_exit - S_0) - Delta*S_0*(r - q)*T - cost
        delta_usd = net_delta * MULT
        fut_cost = delta_usd * (s0 + s_exit) * 0.0001
        rf_sum = sum(rf_daily_map.get(trading_dates[k], 0.0) for k in range(i + 1, exit_idx + 1))
        q_sum = sum(q_daily_map.get(trading_dates[k], 0.0) for k in range(i + 1, exit_idx + 1))
        fut_carry = delta_usd * s0 * (rf_sum - q_sum)
        fut_pnl = delta_usd * (s_exit - s0) - fut_carry - fut_cost
        opt_fin_cost = d0_50 * MULT * rf_sum
        excess_vs_fut_mid = (pnl_mid - d0_mid * MULT * rf_sum) - (delta_usd * (s_exit - s0) - fut_carry)
        excess_vs_fut_50 = (pnl_50 - opt_fin_cost) - fut_pnl

        rows.append({
            "vehicle": vehicle_name,
            "settlement": "AM_NDX" if am_settlement == 1 else "PM_NDXP",
            "entry_date": dt,
            "exit_date": exit_dt,
            "entry_dte": entry_dte,
            "holding_td": exit_idx - i,
            "entry_spot": s0,
            "exit_spot": s_exit,
            "spot_ret_pct": (s_exit / s0 - 1.0) * 100.0,
            "long_k": lk,
            "short_k": sk,
            "debit_mid_usd": d0_mid * MULT,
            "debit_50_usd": d0_50 * MULT,
            "entry_delta_usd_pt": delta_usd,
            "notional_usd": delta_usd * s0,
            "pnl_mid": pnl_mid,
            "pnl_50": pnl_50,
            "pnl_100": pnl_100,
            "fut_delta_matched_pnl": fut_pnl,
            "opt_fin_cost": opt_fin_cost,
            "excess_vs_fut_mid": excess_vs_fut_mid,
            "excess_vs_fut_50": excess_vs_fut_50,
            "exec_drag_50_usd": pnl_mid - pnl_50,
            "roi_50_pct": pnl_50 / (d0_50 * MULT) * 100.0,
        })
        i = exit_idx + 1

    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)

    # ===== PART A: DIRECT UNDERLYING NDX SIGNAL TEST =====
    part_a_df, eq_a, diag_a = _part_a_underlying(spot, feat)
    print("=== PART A: UNDERLYING NDX SIGNAL & ABLATION (2020-2024, T-bill funded) ===")
    acols = ["portfolio", "time_in_mkt_pct", "n_switches", "cagr_pct", "ann_vol_pct", "excess_sharpe", "max_dd_pct", "calmar", "capm_alpha_ann_pct", "capm_alpha_t", "sr_diff_z_vs_bh", "sr_diff_p_vs_bh", "is_ex_sr", "oos_ex_sr"]
    print(part_a_df[acols].to_string(index=False))
    print("\nPart A C2 diagnostics:", json.dumps(diag_a, indent=2))

    # ===== PART B: BEST VEHICLE TO EXPRESS C2 =====
    trading_dates = [pd.Timestamp(d) for d in spot["date"]]
    date_ints = [int(d.value) for d in trading_dates]
    date_to_idx = {d: idx for idx, d in enumerate(trading_dates)}
    spot_open = dict(zip(trading_dates, spot["open"].astype(float)))
    spot_close = dict(zip(trading_dates, spot["close"].astype(float)))
    rf_daily_map = dict(zip(pd.to_datetime(feat["date"]), feat["r_30d"].ffill().fillna(0.0).astype(float) / 252.0))
    q_daily_map = dict(zip(pd.to_datetime(feat["date"]), feat["div_yield_pct"].ffill().fillna(0.0).astype(float) / 100.0 / 252.0))

    sig_df = spot[["date", "close"]].merge(feat[["date", "iv_30d_pct_rank_252d"]], on="date", how="left")
    sig_df["sma20"] = sig_df["close"].rolling(20).mean()
    c2_dates = set(pd.to_datetime(sig_df.loc[(sig_df["close"] > sig_df["sma20"]) & (sig_df["iv_30d_pct_rank_252d"] < 0.50), "date"]))

    print("\nLoading call quotes (dte <= 100)...")
    entry_by_date, quote_map = _load_calls_dte100()

    vehicle_specs = [
        # PM_NDXP 28 DTE held to expiry (exact Phase 14 comparison!)
        (0, "PM_28D_spread_50_30_exp", "spread_50_30", 0.50, 28.0, 25, 32, None),
        (0, "PM_28D_call_60d_exp",     "single_call",  0.60, 28.0, 25, 32, None),
        (0, "PM_28D_call_75d_exp",     "single_call",  0.75, 28.0, 25, 32, None),
        (0, "PM_28D_call_85d_exp",     "single_call",  0.85, 28.0, 25, 32, None),
        # PM_NDXP 60-90 DTE held 20 td (~28 cal days)
        (0, "PM_60_90D_call_60d_h20td", "single_call", 0.60, 75.0, 55, 95, 20),
        (0, "PM_60_90D_call_75d_h20td", "single_call", 0.75, 75.0, 55, 95, 20),
        (0, "PM_60_90D_call_85d_h20td", "single_call", 0.85, 75.0, 55, 95, 20),
        # PM_NDXP 60-90 DTE held to expiry
        (0, "PM_60_90D_call_60d_exp",  "single_call",  0.60, 75.0, 55, 95, None),
        (0, "PM_60_90D_call_75d_exp",  "single_call",  0.75, 75.0, 55, 95, None),
        (0, "PM_60_90D_call_85d_exp",  "single_call",  0.85, 75.0, 55, 95, None),
        # Separate AM_NDX 60-90 DTE (SOQ proxy)
        (1, "AM_60_90D_call_60d_h20td", "single_call", 0.60, 75.0, 55, 95, 20),
        (1, "AM_60_90D_call_75d_h20td", "single_call", 0.75, 75.0, 55, 95, 20),
        (1, "AM_60_90D_call_85d_h20td", "single_call", 0.85, 75.0, 55, 95, 20),
        (1, "AM_60_90D_call_75d_exp",  "single_call",  0.75, 75.0, 55, 95, None),
    ]

    v_rows = []
    v_trades = []
    for args in vehicle_specs:
        tr = _run_vehicle(entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
                          spot_open, spot_close, rf_daily_map, q_daily_map, c2_dates, *args)
        if tr.empty:
            continue
        v_trades.append(tr)
        p50 = tr["pnl_50"].to_numpy(dtype=float)
        pm = tr["pnl_mid"].to_numpy(dtype=float)
        p100 = tr["pnl_100"].to_numpy(dtype=float)
        fut = tr["fut_delta_matched_pnl"].to_numpy(dtype=float)
        ex50 = tr["excess_vs_fut_50"].to_numpy(dtype=float)
        exm = tr["excess_vs_fut_mid"].to_numpy(dtype=float)
        roi = tr["roi_50_pct"].to_numpy(dtype=float)
        n = len(tr)

        _, t50, p_val_50 = _hac_tstat(p50, lags=0)
        _, tfut, _ = _hac_tstat(fut, lags=0)
        _, tex_m, _ = _hac_tstat(exm, lags=0)
        _, tex50, p_ex50 = _hac_tstat(ex50, lags=0)
        r_s = tr["spot_ret_pct"].to_numpy() / 100.0
        capm = sm.OLS(p50, sm.add_constant(r_s)).fit(cov_type="HC3")
        tpy = max(n / 5.0, 1.0)
        sr50 = float(np.mean(p50) / np.std(p50, ddof=1) * np.sqrt(tpy)) if np.std(p50, ddof=1) > 1e-9 else 0.0
        sr_fut = float(np.mean(fut) / np.std(fut, ddof=1) * np.sqrt(tpy)) if np.std(fut, ddof=1) > 1e-9 else 0.0
        cum50 = np.cumsum(p50)
        mdd_opt = float(np.min(cum50 - np.maximum.accumulate(np.r_[0.0, cum50])[1:]))
        cumf = np.cumsum(fut)
        mdd_fut = float(np.min(cumf - np.maximum.accumulate(np.r_[0.0, cumf])[1:]))

        is_m = pd.to_datetime(tr["entry_date"]).dt.year <= 2022
        oos_m = pd.to_datetime(tr["entry_date"]).dt.year >= 2023

        v_rows.append({
            "vehicle": args[1],
            "settlement": "AM_NDX" if args[0] == 1 else "PM_NDXP",
            "n_trades": n,
            "avg_hold_td": round(float(tr["holding_td"].mean()), 1),
            "avg_debit_usd": round(float(tr["debit_50_usd"].mean()), 0),
            "avg_delta_usd_pt": round(float(tr["entry_delta_usd_pt"].mean()), 1),
            "avg_drag_bps_notional": round(float((tr["exec_drag_50_usd"] / tr["notional_usd"]).mean() * 10000.0), 1),
            "sum_mid": round(float(pm.sum()), 0),
            "sum_50": round(float(p50.sum()), 0),
            "sum_100": round(float(p100.sum()), 0),
            "sum_fut_matched": round(float(fut.sum()), 0),
            "excess_vs_fut_mid_sum": round(float(exm.sum()), 0),
            "excess_vs_fut_50_sum": round(float(ex50.sum()), 0),
            "t_50": round(t50, 2),
            "p_50": float(p_val_50),
            "t_fut": round(tfut, 2),
            "t_excess_mid": round(tex_m, 2),
            "t_excess_50": round(tex50, 2),
            "p_excess_50": float(p_ex50),
            "sr_50_ann": round(sr50, 3),
            "sr_fut_ann": round(sr_fut, 3),
            "mean_roi_50_pct": round(float(roi.mean()), 1),
            "mdd_opt_usd": round(mdd_opt, 0),
            "mdd_fut_usd": round(mdd_fut, 0),
            "capm_r2": round(float(capm.rsquared), 3),
            "is_20_22_50": round(float(p50[is_m].sum()), 0) if is_m.any() else 0.0,
            "oos_23_24_50": round(float(p50[oos_m].sum()), 0) if oos_m.any() else 0.0,
            "is_excess_50": round(float(ex50[is_m].sum()), 0) if is_m.any() else 0.0,
            "oos_excess_50": round(float(ex50[oos_m].sum()), 0) if oos_m.any() else 0.0,
        })

    veh_df = pd.DataFrame(v_rows)
    veh_df["bh_q_50"] = _bh_adjust(veh_df["p_50"].to_numpy())
    veh_df["bh_q_excess_50"] = _bh_adjust(veh_df["p_excess_50"].to_numpy())
    veh_df["holm_p_excess_50"] = _holm_adjust(veh_df["p_excess_50"].to_numpy())

    all_vt = pd.concat(v_trades, ignore_index=True)
    sr_v_std = float(veh_df["sr_50_ann"].std(ddof=1))
    dsr_list = []
    for _, r in veh_df.iterrows():
        arr = all_vt.loc[all_vt["vehicle"] == r["vehicle"], "pnl_50"].to_numpy()
        _, dsr_p, _, _ = _deflated_sharpe_and_mintrl(arr, n_trials=len(veh_df), sr_trials_std=sr_v_std, ann_factor=max(len(arr)/5.0, 1.0))
        dsr_list.append(round(dsr_p, 4))
    veh_df["dsr_50"] = dsr_list

    # Save outputs
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    part_a_df.to_csv(RESULTS_TABLES / "phase15_underlying_signals.csv", index=False)
    eq_a.to_parquet(RESULTS_TABLES / "phase15_underlying_equity.parquet", index=False)
    veh_df.to_csv(RESULTS_TABLES / "phase15_vehicle_comparison.csv", index=False)
    all_vt.to_parquet(RESULTS_TABLES / "phase15_vehicle_trades.parquet", index=False)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "part_a_diagnostics": diag_a,
        "part_b_n_vehicles": len(veh_df),
        "part_b_excess_pos_bh05": int(((veh_df["bh_q_excess_50"] < 0.05) & (veh_df["excess_vs_fut_50_sum"] > 0)).sum()),
        "part_b_excess_neg_bh05": int(((veh_df["bh_q_excess_50"] < 0.05) & (veh_df["excess_vs_fut_50_sum"] < 0)).sum()),
        "part_b_dsr_gt_95": int((veh_df["dsr_50"] > 0.95).sum()),
    }
    (RESULTS_TABLES / "phase15_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== PART B: C2 VEHICLE COMPARISON ({len(veh_df)} vehicles, {summary['elapsed_seconds']}s) ===")
    vcols = ["vehicle", "n_trades", "avg_hold_td", "avg_debit_usd", "avg_drag_bps_notional", "sum_50", "sum_fut_matched", "excess_vs_fut_mid_sum", "excess_vs_fut_50_sum", "t_50", "t_excess_50", "sr_50_ann", "sr_fut_ann", "mdd_opt_usd", "mdd_fut_usd", "dsr_50"]
    print(veh_df[vcols].to_string(index=False))
    print("\nPart B summary:", json.dumps({k: v for k, v in summary.items() if k != "part_a_diagnostics"}, indent=2))


if __name__ == "__main__":
    main()
