"""Phase 18 — Fractional Sizing (2%–50%), Exact Kelly Curves & Whole-Contract Feasibility.

Answers two questions:
  1. Across ALL 7 Phase 16 headline winners + key Phase 17 / SMA30 spreads (12 strategies total),
     what happens to a $20,000 account when risking f in {2%, 5%, 10%, 15%, 20%, 30%, 50%} of equity
     per trade (continuous / XND-QQQ-equivalent fractional sizing, T-bills on idle cash)?
  2. What is each strategy's exact empirical Kelly fraction f* (and half-Kelly), what happens when
     IS (2020-2022) Kelly is applied OOS (2023-2024), and what minimum account size is needed to run
     actual whole-contract NDX (100x) at 5% or 10% risk per trade?

Also cross-checks Phase 17's top 3 narrow-spread standouts on AM_NDX (SOQ proxy) and runs
delta-hedged beta checks so risk-adjusted alpha vs NDX remains front and center.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy.optimize import minimize_scalar

from src.data_loading import DATA_PROCESSED, RESULTS_TABLES, load_daily_features, load_processed
from src.phase12_statistical_audit import _hac_tstat
from src.phase16_mega_backtest import (
    DTE_BUCKETS,
    EXIT_NAMES,
    _build_signals,
    _eval_single_path_pnl,
    _load_quotes_dict,
    _pick_legs,
)
from src.phase17_small_account_20k import _pick_structure, _settle_value_1lot

START_EQ = 20000.0
FRACS = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]


def _extract_p16_trades(
    struct: str, side_kind: str, dte_lbl: str, entry_name: str, exit_name: str,
    am_settlement: int, entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
    spot_open, spot_close, below_sma30, sigs, alpha: float = 0.5, fee_per_leg: float = 1.0,
) -> pd.DataFrame:
    dte_map = {k: (tgt, lo, hi) for k, tgt, lo, hi in DTE_BUCKETS}
    tgt, lo, hi = dte_map[dte_lbl]
    sig = sigs[entry_name]
    ex_i = EXIT_NAMES.index(exit_name)
    n_days = len(trading_dates)
    i = 0
    rows = []
    while i < n_days - 2:
        if not sig[i]:
            i += 1
            continue
        dt = trading_dates[i]
        od = entry_by_date.get(dt)
        if od is None or od.empty:
            i += 1
            continue
        f_sub = od[od["dte"].between(lo, hi)]
        if f_sub.empty:
            i += 1
            continue
        exps = f_sub[["exdate", "dte"]].drop_duplicates()
        best = exps.iloc[(exps["dte"] - tgt).abs().argmin()]
        f_ex = pd.Timestamp(best["exdate"])
        f_dte = int(best["dte"])
        chain = f_sub[f_sub["exdate"] == f_ex]
        back_chain = None
        if struct == "call_calendar":
            b_sub = od[(od["exdate"] > f_ex) & od["dte"].between(f_dte + 20, f_dte + 42)]
            if b_sub.empty:
                i += 1
                continue
            b_exps = b_sub[["exdate", "dte"]].drop_duplicates()
            b_ex = pd.Timestamp(b_exps.iloc[(b_exps["dte"] - (f_dte + 28.0)).abs().argmin()]["exdate"])
            back_chain = b_sub[b_sub["exdate"] == b_ex]
        legs = _pick_legs(chain, struct, back_chain)
        if legs is None:
            i += 1
            continue
        if f_ex in date_to_idx:
            exp_idx = date_to_idx[f_ex]
        else:
            cands = [kk for kk in range(i + 1, n_days) if trading_dates[kk] >= f_ex]
            if not cands:
                break
            exp_idx = cands[0]
        res = _eval_single_path_pnl(
            legs, struct, side_kind, i, exp_idx, trading_dates, date_ints,
            quote_map, spot_open, spot_close, below_sma30, am_settlement, alpha, fee_per_leg,
        )
        if res is None:
            i += 1
            continue
        j_ex = int(res["exit_idx"][ex_i])
        dt_ex = trading_dates[j_ex]
        s0 = spot_close[dt]
        s1 = spot_open[dt_ex] if (bool(res["is_exp"][ex_i]) and am_settlement == 1) else spot_close[dt_ex]
        pnl = float(res["pnl"][ex_i])
        cap = float(res["cap_req"])
        rows.append({
            "entry_idx": i,
            "exit_idx": j_ex,
            "entry_date": dt,
            "exit_date": dt_ex,
            "cap_req": cap,
            "pnl": pnl,
            "ret_on_cap": pnl / max(cap, 1.0),
            "dh_pnl": pnl - res["entry_delta_usd_pt"] * (s1 - s0),
            "spot_ret": s1 / s0 - 1.0,
            "year": dt.year,
        })
        i = j_ex + 1
    return pd.DataFrame(rows)


def _extract_p17_trades(
    kind: str, width: float, dte_tgt: float, dte_lo: int, dte_hi: int,
    sig_bool: np.ndarray, am_settlement: int, entry_by_date, trading_dates, date_to_idx,
    spot_open, spot_close, alpha: float = 0.5, fee_per_leg: float = 1.0,
) -> pd.DataFrame:
    n_days = len(trading_dates)
    i = 0
    rows = []
    while i < n_days - 2:
        if not sig_bool[i]:
            i += 1
            continue
        dt = trading_dates[i]
        od = entry_by_date.get(dt)
        if od is None or od.empty:
            i += 1
            continue
        picked = _pick_structure(od, kind, width, dte_tgt, dte_lo, dte_hi, alpha)
        if picked is None:
            i += 1
            continue
        exdate = picked["exdate"]
        if exdate in date_to_idx:
            exp_idx = date_to_idx[exdate]
        else:
            cands = [kk for kk in range(i + 1, n_days) if trading_dates[kk] >= exdate]
            if not cands:
                break
            exp_idx = cands[0]
        if exp_idx <= i:
            i += 1
            continue
        dt_ex = trading_dates[exp_idx]
        s0 = spot_close[dt]
        s1 = spot_open[dt_ex] if am_settlement == 1 else spot_close[dt_ex]
        fee_tot = picked["n_legs"] * fee_per_leg
        pnl = _settle_value_1lot(picked, s1) - fee_tot
        cap = float(picked["risk_1lot"])
        rows.append({
            "entry_idx": i,
            "exit_idx": exp_idx,
            "entry_date": dt,
            "exit_date": dt_ex,
            "cap_req": cap,
            "pnl": pnl,
            "ret_on_cap": pnl / max(cap, 1.0),
            "dh_pnl": pnl - picked["delta_1lot"] * (s1 - s0),
            "spot_ret": s1 / s0 - 1.0,
            "year": dt.year,
        })
        i = exp_idx + 1
    return pd.DataFrame(rows)


def _sim_fractional(tdf: pd.DataFrame, rf_daily: np.ndarray, n_days: int, f: float) -> tuple[dict, np.ndarray]:
    """Exact continuous fractional sizing: deploy f * equity per trade, T-bills on (1 - f)*equity."""
    eq = START_EQ
    eq_curve = np.full(n_days, START_EQ, dtype=np.float64)
    last_i = 0
    ruined = False

    for _, r in tdf.iterrows():
        i0, i1 = int(r["entry_idx"]), int(r["exit_idx"])
        for jj in range(last_i + 1, i0 + 1):
            eq *= (1.0 + rf_daily[jj])
            eq_curve[jj] = eq
        if ruined or eq <= 1.0:
            eq_curve[i0:i1 + 1] = eq
            last_i = i1
            continue
        for jj in range(i0 + 1, i1 + 1):
            eq *= (1.0 + (1.0 - f) * rf_daily[jj])
            eq_curve[jj] = eq
        # Trade return on deployed fraction f
        trade_pnl = f * eq * float(r["ret_on_cap"])
        eq = max(eq + trade_pnl, 0.0)
        eq_curve[i1] = eq
        if eq <= 1.0:
            ruined = True
        last_i = i1

    for jj in range(last_i + 1, n_days):
        eq *= (1.0 + rf_daily[jj])
        eq_curve[jj] = eq

    rets = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-9)
    ex_r = rets - rf_daily[1:]
    peak = np.maximum.accumulate(eq_curve)
    mdd = float((eq_curve / np.maximum(peak, 1e-9) - 1.0).min() * 100.0)
    cagr = float((eq_curve[-1] / START_EQ) ** (252.0 / (n_days - 1)) - 1.0) * 100.0 if eq_curve[-1] > 1 else -100.0
    sr = float(np.mean(ex_r) / np.std(ex_r, ddof=1) * np.sqrt(252.0)) if np.std(ex_r, ddof=1) > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-4 else 0.0
    return {
        "frac_pct": round(f * 100.0, 1),
        "end_eq": round(float(eq_curve[-1]), 0),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(mdd, 2),
        "min_eq": round(float(eq_curve.min()), 0),
        "calmar": round(calmar, 3),
        "excess_sharpe": round(sr, 3),
        "ruined": bool(ruined),
    }, eq_curve


def _exact_kelly(rets: np.ndarray) -> float:
    """Empirical full-Kelly fraction maximizing mean log(1 + f * R) over safe domain [0, f_max]."""
    if len(rets) < 3 or np.mean(rets) <= 0:
        return 0.0
    worst = float(np.min(rets))
    # Ensure 1 + f * worst >= 0.02
    f_max = 1.0 if worst >= -0.01 else min(1.0, 0.98 / abs(worst))
    if f_max <= 0.001:
        return 0.0
    res = minimize_scalar(
        lambda f: -float(np.mean(np.log(np.maximum(1.0 + f * rets, 1e-9)))),
        bounds=(0.0, f_max),
        method="bounded",
    )
    return float(res.x)


def main() -> None:
    t0 = time.time()
    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)
    trading_dates = [pd.Timestamp(d) for d in spot["date"]]
    date_ints = [int(d.value) for d in trading_dates]
    date_to_idx = {d: idx for idx, d in enumerate(trading_dates)}
    spot_open = dict(zip(trading_dates, spot["open"].astype(float)))
    spot_close = dict(zip(trading_dates, spot["close"].astype(float)))
    rf_daily = feat["r_30d"].ffill().fillna(0.0).to_numpy(dtype=float) / 252.0
    sigs, below_sma30 = _build_signals(spot, feat)
    n_days = len(trading_dates)

    print("Loading PM_NDXP quotes (dte <= 105)...")
    pm_entry, pm_qmap = _load_quotes_dict(am_settlement=0, max_dte=105)

    # Extract exact trade streams for ALL 12 strategies!
    streams: dict[str, pd.DataFrame] = {}
    p16_specs = [
        ("P16_short_straddle_42D_E15",    "short_straddle", "credit", "42D", "E15_term_inverted",       "X01_hold_expiry"),
        ("P16_short_strangle_42D_E15",    "short_strangle", "credit", "42D", "E15_term_inverted",       "X01_hold_expiry"),
        ("P16_iron_condor_42D_E15",       "iron_condor",    "credit", "42D", "E15_term_inverted",       "X01_hold_expiry"),
        ("P16_long_straddle_21D_E09",     "long_straddle",  "debit",  "21D", "E09_above_sma50_pullback","X01_hold_expiry"),
        ("P16_long_strangle_28D_E14_X06", "long_strangle",  "debit",  "28D", "E14_high_iv_rank_70",     "X06_tp50_sl60_7dte"),
        ("P16_call_debit_14D_E01",        "call_debit",     "debit",  "14D", "E01_always_in",           "X01_hold_expiry"),
        ("P16_call_calendar_14D_E11",     "call_calendar",  "debit",  "14D", "E11_rsi14_gt_65",         "X01_hold_expiry"),
        ("P16_short_strangle_21D_E04_X03","short_strangle", "credit", "21D", "E04_sma30_cross_up",      "X03_exit_14dte"),
    ]
    for nm, st, sk, dl, en, ex in p16_specs:
        streams[nm] = _extract_p16_trades(st, sk, dl, en, ex, 0, pm_entry, pm_qmap, trading_dates, date_ints, date_to_idx, spot_open, spot_close, below_sma30, sigs)

    p17_specs = [
        ("P17_CD_14D_w150_E01",  "call_debit", 150, 14, 11, 17, "E01_always_in"),
        ("P17_CD_14D_w100_E08",  "call_debit", 100, 14, 11, 17, "E08_above_sma20_low_iv"),
        ("P17_CD_28D_w150_E08",  "call_debit", 150, 28, 25, 31, "E08_above_sma20_low_iv"),
        ("P17_BPC_42D_w100_E15", "put_credit", 100, 42, 39, 45, "E15_term_inverted"),
    ]
    for nm, kd, wd, dtgt, dlo, dhi, en in p17_specs:
        streams[nm] = _extract_p17_trades(kd, wd, dtgt, dlo, dhi, sigs[en], 0, pm_entry, trading_dates, date_to_idx, spot_open, spot_close)

    # Run fractional sweep f in {2%, 5%, 10%, 15%, 20%, 30%, 50%} + Kelly diagnostics!
    sweep_rows = []
    kelly_rows = []
    eq_curves_10pct = {"date": trading_dates}
    eq_curves_20pct = {"date": trading_dates}
    eq_curves_50pct = {"date": trading_dates}

    for nm, tdf in streams.items():
        rets = tdf["ret_on_cap"].to_numpy(dtype=float)
        yrs = tdf["year"].to_numpy(dtype=int)
        avg_cap = float(tdf["cap_req"].mean())
        worst_r = float(np.min(rets) * 100.0)
        mean_r = float(np.mean(rets) * 100.0)
        f_star_full = _exact_kelly(rets)
        f_half = 0.5 * f_star_full
        f_is = _exact_kelly(rets[yrs <= 2022])
        # Apply IS Kelly out-of-sample on 2023-2024 (test if IS Kelly overbets!)
        oos_r = rets[yrs >= 2023]
        oos_geom_is_kelly = float(np.prod(np.maximum(1.0 + f_is * oos_r, 0.0)) - 1.0) * 100.0 if len(oos_r) else 0.0
        oos_geom_10pct = float(np.prod(np.maximum(1.0 + 0.10 * oos_r, 0.0)) - 1.0) * 100.0 if len(oos_r) else 0.0
        # Delta-hedged & CAPM R2 audit
        _, t_p, _ = _hac_tstat(tdf["pnl"].to_numpy(), lags=0)
        _, t_dh, _ = _hac_tstat(tdf["dh_pnl"].to_numpy(), lags=0)
        r2 = float(sm.OLS(tdf["pnl"].to_numpy(), sm.add_constant(tdf["spot_ret"].to_numpy())).fit().rsquared) if len(tdf) >= 6 else np.nan

        kelly_rows.append({
            "strategy": nm,
            "n_trades": len(tdf),
            "avg_cap_1lot": round(avg_cap, 0),
            "min_acct_for_10pct_ndx": round(avg_cap / 0.10, 0),
            "min_acct_for_5pct_ndx": round(avg_cap / 0.05, 0),
            "mean_roc_pct": round(mean_r, 2),
            "worst_roc_pct": round(worst_r, 1),
            "win_pct": round(float((rets > 0).mean() * 100.0), 1),
            "full_kelly_pct": round(f_star_full * 100.0, 1),
            "half_kelly_pct": round(f_half * 100.0, 1),
            "is_kelly_pct": round(f_is * 100.0, 1),
            "oos_ret_at_is_kelly_pct": round(oos_geom_is_kelly, 1),
            "oos_ret_at_10pct_pct": round(oos_geom_10pct, 1),
            "t_pnl": round(t_p, 2),
            "dh_t": round(t_dh, 2),
            "capm_r2": round(r2, 3) if np.isfinite(r2) else None,
        })

        for f in FRACS:
            m, eqc = _sim_fractional(tdf, rf_daily, n_days, f)
            sweep_rows.append({"strategy": nm, **m})
            if f == 0.10:
                eq_curves_10pct[nm] = eqc
            elif f == 0.20:
                eq_curves_20pct[nm] = eqc
            elif f == 0.50:
                eq_curves_50pct[nm] = eqc

    # Also cross-check Phase 17's 3 narrow-spread standouts on AM_NDX (SOQ proxy!)
    print("\nLoading AM_NDX quotes for cross-check on Phase 17 narrow-spread standouts...")
    am_entry, _ = _load_quotes_dict(am_settlement=1, max_dte=65)
    am_chk_rows = []
    for nm, kd, wd, dtgt, dlo, dhi, en in p17_specs:
        tdf_am = _extract_p17_trades(kd, wd, dtgt, dlo, dhi, sigs[en], 1, am_entry, trading_dates, date_to_idx, spot_open, spot_close)
        if tdf_am.empty:
            continue
        p = tdf_am["pnl"].to_numpy()
        dh = tdf_am["dh_pnl"].to_numpy()
        y = tdf_am["year"].to_numpy()
        _, tp, _ = _hac_tstat(p, lags=0)
        _, tdh, _ = _hac_tstat(dh, lags=0)
        r2 = float(sm.OLS(p, sm.add_constant(tdf_am["spot_ret"].to_numpy())).fit().rsquared) if len(tdf_am) >= 6 else np.nan
        am_chk_rows.append({
            "strategy": nm, "settlement": "AM_NDX", "n_trades": len(tdf_am),
            "sum_pnl": round(float(p.sum()), 0),
            "is_pnl": round(float(p[y <= 2022].sum()), 0) if (y <= 2022).any() else 0.0,
            "oos_pnl": round(float(p[y >= 2023].sum()), 0) if (y >= 2023).any() else 0.0,
            "win_pct": round(float((p > 0).mean() * 100.0), 1),
            "t_pnl": round(tp, 2), "dh_t": round(tdh, 2), "capm_r2": round(r2, 3) if np.isfinite(r2) else None,
        })

    sweep_df = pd.DataFrame(sweep_rows)
    kelly_df = pd.DataFrame(kelly_rows)
    am_chk_df = pd.DataFrame(am_chk_rows)

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(RESULTS_TABLES / "phase18_fractional_sweep.csv", index=False)
    kelly_df.to_csv(RESULTS_TABLES / "phase18_kelly_and_min_acct.csv", index=False)
    am_chk_df.to_csv(RESULTS_TABLES / "phase18_p17_am_check.csv", index=False)
    pd.DataFrame(eq_curves_10pct).to_parquet(RESULTS_TABLES / "phase18_eq_10pct.parquet", index=False)
    pd.DataFrame(eq_curves_20pct).to_parquet(RESULTS_TABLES / "phase18_eq_20pct.parquet", index=False)
    pd.DataFrame(eq_curves_50pct).to_parquet(RESULTS_TABLES / "phase18_eq_50pct.parquet", index=False)

    print(f"\n=== PHASE 18 COMPLETE ({time.time()-t0:.1f}s) — FRACTIONAL SIZING ($20k start, XND/QQQ-equiv) ===")
    print("\n--- ENDING EQUITY MATRIX ($20,000 start) BY RISK FRACTION f ---")
    piv_eq = sweep_df.pivot(index="strategy", columns="frac_pct", values="end_eq")
    print(piv_eq.to_string())

    print("\n--- MAX DRAWDOWN (%) MATRIX BY RISK FRACTION f ---")
    piv_dd = sweep_df.pivot(index="strategy", columns="frac_pct", values="max_dd_pct")
    print(piv_dd.to_string())

    print("\n--- EXCESS SHARPE MATRIX BY RISK FRACTION f ---")
    piv_sr = sweep_df.pivot(index="strategy", columns="frac_pct", values="excess_sharpe")
    print(piv_sr.to_string())

    print("\n--- EMPIRICAL KELLY, IS->OOS CHECK & MINIMUM WHOLE-CONTRACT NDX ACCOUNT SIZE ---")
    print(kelly_df.to_string(index=False))

    print("\n--- AM_NDX SEPARATE CHECK ON PHASE 17 NARROW SPREADS (SOQ proxy) ---")
    print(am_chk_df.to_string(index=False))


if __name__ == "__main__":
    main()
