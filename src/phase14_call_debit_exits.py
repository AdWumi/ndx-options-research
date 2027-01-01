"""Phase 14 — Call Debit Spreads: DTE (21, 28, 35-45), Zero-Lookahead Entries & Adaptive Exits.

Tests strictly separate AM_NDX (am_settlement=1, SOQ proxy!) and PM_NDXP (am_settlement=0)
call debit spreads across:
  - DTE buckets: 21 DTE [18-24], 28 DTE [25-32], 35-45 DTE [35-45]
  - Primary spread: 50d long call / 30d short call (delta-anchored; scales across NDX 7k->22k)
  - Secondary width sensitivity (on PM C0): 50d long / +$300 short call
  - Entry rules (all strictly zero-lookahead, max 1 open trade per config, re-enter >= t+1):
      C0_always_in        — Enter whenever flat (unconditional baseline)
      C1_pullback_uptrend — close > SMA50 and trailing 5d return < 0
      C2_breakout_lowiv   — close > SMA20 and iv_30d_pct_rank_252d < 0.50
      C3_vol_stress       — iv_30d_pct_rank_252d > 0.70 or is_term_inverted
  - Exit rules (path-dependent daily EOD state machine, evaluated on real bid/offer quotes):
      E0_hold_expiry            — Hold to expiry (baseline; cash-settled $0 close fee)
      E1_time_7dte              — Exit when DTE <= 7
      E2_tp50_sl60_7dte         — TP +50% on debit, SL -60% on debit, or DTE <= 7
      E3_user_dd_upgrade        — User literal rule: SL -60%, DTE <= 7; at +50% ROI, exit
                                  UNLESS max peak-to-trough drawdown so far >= 10%, in which
                                  case hold for +75% ROI OR 10% trailing drawdown from peak
      E4_runner_at50_to75       — Runner variant: SL -60%, DTE <= 7; at +50% ROI, switch to
                                  runner mode targeting +75% ROI OR 10% trailing DD from peak
      E5_tp50maxprof_sl60_7dte  — TP at 50% of MAX PROFIT (width - debit), SL -60%, DTE <= 7

Also includes:
  - Synthetic unit tests verifying every exit state machine edge case
  - Comparison of peak-to-trough MDD vs entry-dip drawdown for E3
  - Fills at mid (alpha=0, $0 fee), 50% half-spread + $1/leg, and 100% B/A + $1/leg
  - Multiple testing (BH FDR, Holm FWER, DSR) across M=72 core PM_NDXP configs
  - IS (2020-2022) vs OOS (2023-2024), stop-loss gap-through audit, CAPM & delta-hedged alpha
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from src.data_loading import DATA_PROCESSED, RESULTS_TABLES, load_daily_features, load_processed
from src.phase12_statistical_audit import _bh_adjust, _deflated_sharpe_and_mintrl, _hac_tstat, _holm_adjust

MULT = 100.0
DTE_BUCKETS = [
    ("21D", 21.0, 18, 24),
    ("28D", 28.0, 25, 32),
    ("35_45D", 40.0, 35, 45),
]
ENTRY_RULES = [
    "C0_always_in",
    "C1_pullback_uptrend",
    "C2_breakout_lowiv",
    "C3_vol_stress",
]
EXIT_RULES = [
    "E0_hold_expiry",
    "E1_time_7dte",
    "E2_tp50_sl60_7dte",
    "E3_user_dd_upgrade",
    "E4_runner_at50_to75",
    "E5_tp50maxprof_sl60_7dte",
]


def _exec_px(bid: float, offer: float, side: int, alpha: float) -> float:
    mid = 0.5 * (bid + offer)
    half = 0.5 * (offer - bid)
    return mid + side * alpha * half


def _eval_exit_step(
    exit_rule: str,
    v_t: float,
    d0: float,
    width: float,
    dte_t: int,
    state: dict,
    dd_mode: str = "peak_to_trough",
) -> str | None:
    """Evaluate one trading day step of a call-debit exit state machine.

    Mutates `state` in place (hwm, mdd_so_far, extended, ext_hwm).
    Returns exit_reason string or None to hold.
    """
    r_t = (v_t - d0) / d0
    # Update running drawdown trackers
    if v_t > state["hwm"]:
        state["hwm"] = v_t
    if dd_mode == "peak_to_trough":
        cur_dd = (state["hwm"] - v_t) / max(state["hwm"], 1e-12)
    else:
        cur_dd = max(0.0, -r_t)  # dip below entry debit
    if cur_dd > state["mdd_so_far"]:
        state["mdd_so_far"] = cur_dd

    if exit_rule == "E0_hold_expiry":
        return None

    # Common time & stop-loss floors for E1-E5
    if exit_rule == "E1_time_7dte":
        return "dte_7" if dte_t <= 7 else None

    if r_t <= -0.60:
        return "sl_60"

    if exit_rule == "E2_tp50_sl60_7dte":
        if r_t >= 0.50:
            return "tp_50"
        return "dte_7" if dte_t <= 7 else None

    if exit_rule == "E5_tp50maxprof_sl60_7dte":
        max_prof = max(width - d0, 1e-12)
        if (v_t - d0) >= 0.50 * max_prof:
            return "tp_50_maxprof"
        return "dte_7" if dte_t <= 7 else None

    if exit_rule == "E3_user_dd_upgrade":
        if not state["extended"]:
            if r_t >= 0.50:
                if state["mdd_so_far"] >= 0.10:
                    # Upgrade into extended mode waiting for +75% or 10% trailing DD
                    state["extended"] = True
                    state["ext_hwm"] = v_t
                    if r_t >= 0.75:
                        return "tp_75_after_dd"
                    return "dte_7" if dte_t <= 7 else None
                return "tp_50_clean"
            return "dte_7" if dte_t <= 7 else None
        else:
            if v_t > state["ext_hwm"]:
                state["ext_hwm"] = v_t
            if r_t >= 0.75:
                return "tp_75_after_dd"
            ext_dd = (state["ext_hwm"] - v_t) / max(state["ext_hwm"], 1e-12)
            if ext_dd >= 0.10:
                return "dd10_after_upgrade"
            return "dte_7" if dte_t <= 7 else None

    if exit_rule == "E4_runner_at50_to75":
        if not state["extended"]:
            if r_t >= 0.50:
                state["extended"] = True
                state["ext_hwm"] = v_t
                if r_t >= 0.75:
                    return "tp_75_runner"
                return "dte_7" if dte_t <= 7 else None
            return "dte_7" if dte_t <= 7 else None
        else:
            if v_t > state["ext_hwm"]:
                state["ext_hwm"] = v_t
            if r_t >= 0.75:
                return "tp_75_runner"
            ext_dd = (state["ext_hwm"] - v_t) / max(state["ext_hwm"], 1e-12)
            if ext_dd >= 0.10:
                return "trail10_runner"
            return "dte_7" if dte_t <= 7 else None

    raise ValueError(f"Unknown exit_rule: {exit_rule}")


def _run_unit_tests() -> None:
    """Synthetic edge-case tests guaranteeing exact state-machine behavior."""
    def sim_path(rule, vals, dtes, d0=100.0, width=250.0, dd_mode="peak_to_trough"):
        st = {"hwm": d0, "mdd_so_far": 0.0, "extended": False, "ext_hwm": d0}
        for i, (v, dte) in enumerate(zip(vals, dtes)):
            r = _eval_exit_step(rule, v, d0, width, dte, st, dd_mode=dd_mode)
            if r is not None:
                return i, r, v
        return -1, "expiry", vals[-1]

    # 1. Clean winner hits +50% with MDD < 10% -> E3 exits tp_50_clean; E4 keeps running to +75%!
    assert sim_path("E3_user_dd_upgrade", [110, 130, 152, 165, 178], [20, 19, 18, 17, 16]) == (2, "tp_50_clean", 152)
    assert sim_path("E4_runner_at50_to75", [110, 130, 152, 165, 178], [20, 19, 18, 17, 16]) == (4, "tp_75_runner", 178)
    # 2. Dipped 15% (100->85), rallies to 152 (+52%) -> E3 upgrades, hits 176 (+76%) -> tp_75_after_dd!
    assert sim_path("E3_user_dd_upgrade", [85, 120, 152, 165, 176], [20, 19, 18, 17, 16]) == (4, "tp_75_after_dd", 176)
    # 3. Dipped 15%, rallies to 155, then pulls back 11% from 155 (137.95) -> dd10_after_upgrade!
    assert sim_path("E3_user_dd_upgrade", [85, 155, 145, 137], [20, 19, 18, 17]) == (3, "dd10_after_upgrade", 137)
    # 4. Huge gap up past +75% on same day as +50% with prior DD -> exits immediately tp_75_after_dd!
    assert sim_path("E3_user_dd_upgrade", [85, 182], [20, 19]) == (1, "tp_75_after_dd", 182)
    # 5. Stop-loss -60% gap-through
    assert sim_path("E3_user_dd_upgrade", [90, 35, 150], [20, 19, 18]) == (1, "sl_60", 35)
    # 6. 7DTE forced exit even when flat
    assert sim_path("E2_tp50_sl60_7dte", [105, 108, 110], [9, 8, 7]) == (2, "dte_7", 110)
    # 7. E5 TP = 50% of max profit (d0=100, width=250 -> max_prof=150 -> TP at 100+75=175)
    assert sim_path("E5_tp50maxprof_sl60_7dte", [152, 174, 176], [20, 19, 18]) == (2, "tp_50_maxprof", 176)
    # 8. Peak-to-trough DD != entry dip: 100 -> 125 -> 110 (DD=12% from peak, never below entry!) -> upgrades!
    assert sim_path("E3_user_dd_upgrade", [125, 110, 152, 176], [20, 19, 18, 17], dd_mode="peak_to_trough") == (3, "tp_75_after_dd", 176)
    assert sim_path("E3_user_dd_upgrade", [125, 110, 152, 176], [20, 19, 18, 17], dd_mode="entry_dip") == (2, "tp_50_clean", 152)
    # 9. E0 ignores all triggers
    assert sim_path("E0_hold_expiry", [30, 200, 10], [20, 7, 1]) == (-1, "expiry", 10)
    print("Unit tests passed: 9/9 exit state-machine checks verified.")


def _load_calls_index() -> tuple[dict[pd.Timestamp, pd.DataFrame], dict[tuple, tuple[float, float, float]]]:
    """Load all call options (dte <= 46, valid bid/offer) into fast entry & O(1) mark dicts."""
    t0 = time.time()
    cols = ["date", "exdate", "dte", "am_settlement", "strike", "best_bid", "best_offer", "mid", "delta"]
    entry_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    quote_map: dict[tuple, tuple[float, float, float]] = {}
    total = 0

    for yr in range(2020, 2025):
        tbl = pq.read_table(
            DATA_PROCESSED / "option_prices.parquet",
            columns=cols,
            filters=[
                ("date", ">=", pd.Timestamp(f"{yr}-01-01")),
                ("date", "<=", pd.Timestamp(f"{yr}-12-31")),
                ("cp_flag", "=", "C"),
                ("dte", ">=", 1),
                ("dte", "<=", 46),
            ],
        )
        df = tbl.to_pandas()
        df = df[(df["best_offer"] > df["best_bid"]) & (df["mid"] > 0)].copy()
        total += len(df)
        # Fast dict build for O(1) daily marking: (date_int, am, exdate_int, strike) -> (bid, offer, mid)
        d_arr = df["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        e_arr = df["exdate"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        am_arr = df["am_settlement"].to_numpy(dtype=np.int8)
        k_arr = df["strike"].to_numpy(dtype=np.float64)
        b_arr = df["best_bid"].to_numpy(dtype=np.float64)
        o_arr = df["best_offer"].to_numpy(dtype=np.float64)
        m_arr = df["mid"].to_numpy(dtype=np.float64)
        for d_i, am_i, e_i, k_i, b_i, o_i, m_i in zip(d_arr, am_arr, e_arr, k_arr, b_arr, o_arr, m_arr):
            quote_map[(d_i, am_i, e_i, k_i)] = (b_i, o_i, m_i)

        # Keep slim entry frame (delta not null) for strike picking
        ed = df[df["delta"].notna()][["date", "exdate", "dte", "am_settlement", "strike", "best_bid", "best_offer", "mid", "delta"]]
        for dt, grp in ed.groupby("date", sort=False):
            entry_by_date[pd.Timestamp(dt)] = grp
        print(f"  {yr}: loaded {len(df):,} valid call quotes ({time.time()-t0:.1f}s)")
    print(f"Total call quotes indexed: {total:,} in {time.time()-t0:.1f}s")
    return entry_by_date, quote_map


def _select_spread(
    od: pd.DataFrame,
    am_settlement: int,
    target_dte: float,
    dte_lo: int,
    dte_hi: int,
    spec: str,
) -> tuple | None:
    sub = od[(od["am_settlement"] == am_settlement) & od["dte"].between(dte_lo, dte_hi)]
    if sub.empty:
        return None
    exps = sub[["exdate", "dte"]].drop_duplicates()
    best = exps.iloc[(exps["dte"] - target_dte).abs().argmin()]
    exdate = pd.Timestamp(best["exdate"])
    entry_dte = int(best["dte"])
    chain = sub[sub["exdate"] == exdate]

    lc_pool = chain[chain["delta"].between(0.35, 0.65)]
    if lc_pool.empty:
        return None
    lc = lc_pool.iloc[(lc_pool["delta"] - 0.50).abs().argmin()]
    lk = float(lc["strike"])

    sc_pool = chain[chain["strike"] > lk]
    if sc_pool.empty:
        return None
    if spec == "50d_30d":
        sc_pool = sc_pool[sc_pool["delta"].between(0.15, 0.45)]
        if sc_pool.empty:
            return None
        sc = sc_pool.iloc[(sc_pool["delta"] - 0.30).abs().argmin()]
    elif spec == "50d_w300":
        sc = sc_pool.iloc[(sc_pool["strike"] - (lk + 300.0)).abs().argmin()]
        if not (100.0 <= float(sc["strike"]) - lk <= 500.0):
            return None
    else:
        raise ValueError(spec)

    sk = float(sc["strike"])
    width = sk - lk
    if width <= 0:
        return None
    return (
        exdate, entry_dte, lk, sk, width,
        float(lc["best_bid"]), float(lc["best_offer"]), float(lc["mid"]), float(lc["delta"]),
        float(sc["best_bid"]), float(sc["best_offer"]), float(sc["mid"]), float(sc["delta"]),
    )


def _simulate_config(
    entry_by_date: dict[pd.Timestamp, pd.DataFrame],
    quote_map: dict[tuple, tuple[float, float, float]],
    trading_dates: list[pd.Timestamp],
    date_ints: list[int],
    date_to_idx: dict[pd.Timestamp, int],
    spot_open: dict[pd.Timestamp, float],
    spot_close: dict[pd.Timestamp, float],
    signals: dict[str, set[pd.Timestamp]],
    am_settlement: int,
    dte_label: str,
    target_dte: float,
    dte_lo: int,
    dte_hi: int,
    spec: str,
    entry_rule: str,
    exit_rule: str,
    alpha: float = 0.5,
    fee_per_leg: float = 1.0,
    dd_mode: str = "peak_to_trough",
) -> tuple[pd.DataFrame, dict]:
    """Run one non-overlapping (re-enter >= t+1) call debit spread config."""
    sig_dates = signals[entry_rule]
    trades = []
    skips = {"no_expiry": 0, "bad_debit": 0, "no_exit_quote_fallback": 0}
    i = 0
    n_days = len(trading_dates)
    am_i = np.int8(am_settlement)
    cfg_id = f"{'AM' if am_settlement else 'PM'}__{spec}__{dte_label}__{entry_rule}__{exit_rule}"

    while i < n_days - 2:
        dt = trading_dates[i]
        if dt not in sig_dates:
            i += 1
            continue
        od = entry_by_date.get(dt)
        if od is None or od.empty:
            skips["no_expiry"] += 1
            i += 1
            continue
        picked = _select_spread(od, am_settlement, target_dte, dte_lo, dte_hi, spec)
        if picked is None:
            skips["no_expiry"] += 1
            i += 1
            continue
        (exdate, entry_dte, lk, sk, width,
         lb0, lo0, lm0, ld0, sb0, so0, sm0, sd0) = picked

        # Entry debit under fill regime alpha (buy long at +1, sell short at -1)
        d0_mid = lm0 - sm0
        d0 = _exec_px(lb0, lo0, +1, alpha) - _exec_px(sb0, so0, -1, alpha)
        if not (0.0 < d0_mid < width and 0.0 < d0 < width):
            skips["bad_debit"] += 1
            i += 1
            continue

        # Locate expiry trading index (first trading day >= exdate; if beyond sample end, skip open trade!)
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

        ex_int = np.int64(exdate.value)
        s0 = spot_close[dt]
        d0_delta_usd = (ld0 - sd0) * MULT
        state = {"hwm": d0, "mdd_so_far": 0.0, "extended": False, "ext_hwm": d0}

        exit_idx = exp_idx
        exit_reason = "expiry"
        v_exit = np.nan
        v_exit_mid = np.nan
        missing_marks = 0
        fee_total = 2.0 * fee_per_leg  # open 2 legs

        for j in range(i + 1, exp_idx + 1):
            dj = trading_dates[j]
            if j == exp_idx:
                settle = spot_open[dj] if am_settlement == 1 else spot_close[dj]
                v_exit = max(settle - lk, 0.0) - max(settle - sk, 0.0)
                v_exit_mid = v_exit
                exit_idx = j
                exit_reason = "expiry"
                break
            if exit_rule == "E0_hold_expiry":
                continue

            lq = quote_map.get((date_ints[j], am_i, ex_int, lk))
            sq = quote_map.get((date_ints[j], am_i, ex_int, sk))
            if lq is None or sq is None:
                missing_marks += 1
                continue

            # Liquidation value under fill regime alpha (sell long -1, buy short +1)
            v_t = _exec_px(lq[0], lq[1], -1, alpha) - _exec_px(sq[0], sq[1], +1, alpha)
            v_t = float(np.clip(v_t, 0.0, width))
            v_t_mid = float(np.clip(lq[2] - sm_or_zero(sq[2]), 0.0, width))
            dte_t = (exdate - dj).days
            trig = _eval_exit_step(exit_rule, v_t, d0, width, dte_t, state, dd_mode=dd_mode)
            if trig is not None:
                exit_idx = j
                exit_reason = trig
                v_exit = v_t
                v_exit_mid = v_t_mid
                fee_total = 4.0 * fee_per_leg  # open 2 + close 2 legs
                break

        exit_dt = trading_dates[exit_idx]
        s_exit = spot_open[exit_dt] if (exit_reason == "expiry" and am_settlement == 1) else spot_close[exit_dt]
        pnl_net = (v_exit - d0) * MULT - fee_total
        pnl_mid = (v_exit_mid - d0_mid) * MULT
        # Zero-lookahead static entry delta hedge PnL
        dh_pnl_net = pnl_net - d0_delta_usd * (s_exit - s0)
        roi_gross = (v_exit - d0) / d0
        roi_net = pnl_net / (d0 * MULT)

        trades.append({
            "config_id": cfg_id,
            "settlement": "AM_NDX" if am_settlement == 1 else "PM_NDXP",
            "spec": spec,
            "dte_bucket": dte_label,
            "entry_rule": entry_rule,
            "exit_rule": exit_rule,
            "entry_date": dt,
            "exit_date": exit_dt,
            "exdate": exdate,
            "entry_dte": entry_dte,
            "exit_dte": (exdate - exit_dt).days,
            "holding_td": exit_idx - i,
            "entry_spot": s0,
            "exit_spot": s_exit,
            "spot_ret_pct": (s_exit / s0 - 1.0) * 100.0,
            "long_k": lk,
            "short_k": sk,
            "width_pts": width,
            "debit_mid_usd": d0_mid * MULT,
            "debit_exec_usd": d0 * MULT,
            "debit_pct_width": d0 / width * 100.0,
            "entry_delta_usd_pt": d0_delta_usd,
            "mdd_so_far_pct": state["mdd_so_far"] * 100.0,
            "upgraded_to_ext": bool(state["extended"]),
            "exit_reason": exit_reason,
            "fee_usd": fee_total,
            "pnl_net": pnl_net,
            "pnl_mid": pnl_mid,
            "dh_pnl_net": dh_pnl_net,
            "roi_gross_pct": roi_gross * 100.0,
            "roi_net_pct": roi_net * 100.0,
            "missing_marks": missing_marks,
        })
        # Strictly re-enter >= t + 1 (zero same-bar re-entry)
        i = exit_idx + 1

    return pd.DataFrame(trades), skips


def sm_or_zero(x: float) -> float:
    return x


def _summarize_trades(tr: pd.DataFrame, meta: dict) -> dict:
    if tr.empty:
        return {**meta, "n_trades": 0}
    pnl = tr["pnl_net"].to_numpy(dtype=float)
    pm = tr["pnl_mid"].to_numpy(dtype=float)
    dh = tr["dh_pnl_net"].to_numpy(dtype=float)
    roi = tr["roi_net_pct"].to_numpy(dtype=float)
    deb = tr["debit_exec_usd"].to_numpy(dtype=float)
    r_s = tr["spot_ret_pct"].to_numpy(dtype=float) / 100.0
    n = len(tr)

    m_net, t_net, p_net = _hac_tstat(pnl, lags=0)
    m_mid, t_mid, p_mid = _hac_tstat(pm, lags=0)
    m_dh, t_dh, p_dh = _hac_tstat(dh, lags=0)
    m_roi, t_roi, _ = _hac_tstat(roi, lags=0)

    # Constant $10,000 debit-at-risk scaling (removes 2020->2024 NDX price level distortion!)
    pnl_norm10k = (roi / 100.0) * 10000.0
    tpy = max(n / 5.0, 1.0)
    sr_fixed = (np.mean(pnl) / np.std(pnl, ddof=1) * np.sqrt(tpy)) if (n > 4 and np.std(pnl, ddof=1) > 1e-9) else 0.0
    sr_norm10k = (np.mean(pnl_norm10k) / np.std(pnl_norm10k, ddof=1) * np.sqrt(tpy)) if (n > 4 and np.std(pnl_norm10k, ddof=1) > 1e-9) else 0.0

    # CAPM regression on net PnL vs spot return
    if n >= 10 and np.std(r_s) > 1e-9:
        capm = sm.OLS(pnl, sm.add_constant(r_s)).fit(cov_type="HC3")
        capm_r2, capm_t = float(capm.rsquared), float(capm.tvalues[0])
    else:
        capm_r2, capm_t = np.nan, np.nan

    is_m = pd.to_datetime(tr["entry_date"]).dt.year <= 2022
    oos_m = pd.to_datetime(tr["entry_date"]).dt.year >= 2023

    # Stop-loss gap-through mean ROI
    sl_rows = tr[tr["exit_reason"] == "sl_60"]
    sl_mean_roi = float(sl_rows["roi_gross_pct"].mean()) if len(sl_rows) else np.nan
    days_in_mkt = float(tr["holding_td"].sum()) / 1258.0 * 100.0

    er_counts = tr["exit_reason"].value_counts().to_dict()
    return {
        **meta,
        "n_trades": n,
        "time_in_mkt_pct": round(days_in_mkt, 1),
        "avg_hold_td": round(float(tr["holding_td"].mean()), 1),
        "avg_width_pts": round(float(tr["width_pts"].mean()), 0),
        "avg_debit_usd": round(float(deb.mean()), 0),
        "avg_debit_pct_w": round(float(tr["debit_pct_width"].mean()), 1),
        "win_rate_pct": round(100.0 * float((pnl > 0).mean()), 1),
        "sum_mid": round(float(pm.sum()), 0),
        "sum_net": round(float(pnl.sum()), 0),
        "sum_norm10k": round(float(pnl_norm10k.sum()), 0),
        "mean_net": round(m_net, 1),
        "mean_roi_net_pct": round(m_roi, 2),
        "t_mid": round(t_mid, 3),
        "p_mid": float(p_mid),
        "t_net": round(t_net, 3),
        "p_net": float(p_net),
        "t_roi": round(t_roi, 3),
        "capm_r2": round(capm_r2, 3) if np.isfinite(capm_r2) else None,
        "capm_t_net": round(capm_t, 2) if np.isfinite(capm_t) else None,
        "dh_mean_net": round(m_dh, 1),
        "dh_t_net": round(t_dh, 2),
        "sr_fixed_ann": round(float(sr_fixed), 3),
        "sr_norm10k_ann": round(float(sr_norm10k), 3),
        "is_20_22_net": round(float(pnl[is_m].sum()), 0) if is_m.any() else 0.0,
        "oos_23_24_net": round(float(pnl[oos_m].sum()), 0) if oos_m.any() else 0.0,
        "is_mean_roi_pct": round(float(roi[is_m].mean()), 2) if is_m.any() else np.nan,
        "oos_mean_roi_pct": round(float(roi[oos_m].mean()), 2) if oos_m.any() else np.nan,
        "sl_count": int(len(sl_rows)),
        "sl_mean_gross_roi_pct": round(sl_mean_roi, 1) if np.isfinite(sl_mean_roi) else None,
        "exit_reasons_json": json.dumps(er_counts),
        "missing_marks_total": int(tr["missing_marks"].sum()),
    }


def main() -> None:
    t0 = time.time()
    _run_unit_tests()

    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)
    trading_dates = [pd.Timestamp(d) for d in spot["date"]]
    date_ints = [int(d.value) for d in trading_dates]
    date_to_idx = {d: idx for idx, d in enumerate(trading_dates)}
    spot_open = dict(zip(trading_dates, spot["open"].astype(float)))
    spot_close = dict(zip(trading_dates, spot["close"].astype(float)))

    # Build strictly zero-lookahead entry signal date sets
    sig_df = spot[["date", "close"]].merge(
        feat[["date", "iv_30d_pct_rank_252d", "is_term_inverted"]], on="date", how="left"
    )
    sig_df["sma20"] = sig_df["close"].rolling(20).mean()
    sig_df["sma50"] = sig_df["close"].rolling(50).mean()
    sig_df["ret5d"] = sig_df["close"].pct_change(5)
    signals = {
        "C0_always_in": set(pd.to_datetime(sig_df["date"])),
        "C1_pullback_uptrend": set(pd.to_datetime(sig_df.loc[(sig_df["close"] > sig_df["sma50"]) & (sig_df["ret5d"] < 0), "date"])),
        "C2_breakout_lowiv": set(pd.to_datetime(sig_df.loc[(sig_df["close"] > sig_df["sma20"]) & (sig_df["iv_30d_pct_rank_252d"] < 0.50), "date"])),
        "C3_vol_stress": set(pd.to_datetime(sig_df.loc[(sig_df["iv_30d_pct_rank_252d"] > 0.70) | (sig_df["is_term_inverted"].fillna(False)), "date"])),
    }

    entry_by_date, quote_map = _load_calls_index()

    rows_50 = []
    rows_sens = []
    all_core_trades = []

    # 1. Core PM_NDXP grid: 3 DTE x 4 entries x 6 exits = 72 configs (50% + $1/leg)
    for dlabel, dtarget, dlo, dhi in DTE_BUCKETS:
        for er in ENTRY_RULES:
            for ex in EXIT_RULES:
                tr, sk = _simulate_config(
                    entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
                    spot_open, spot_close, signals, 0, dlabel, dtarget, dlo, dhi,
                    "50d_30d", er, ex, alpha=0.5, fee_per_leg=1.0, dd_mode="peak_to_trough",
                )
                meta = {
                    "group": "core_pm_50d30d",
                    "settlement": "PM_NDXP",
                    "spec": "50d_30d",
                    "dte_bucket": dlabel,
                    "entry_rule": er,
                    "exit_rule": ex,
                    "alpha": 0.5,
                    "fee_per_leg": 1.0,
                }
                rows_50.append(_summarize_trades(tr, meta))
                if not tr.empty:
                    all_core_trades.append(tr)

    # 2. Separate AM_NDX ladder (SOQ proxy!): 3 DTE x C0 & C1 x 6 exits = 36 configs (50% + $1/leg)
    am_rows = []
    for dlabel, dtarget, dlo, dhi in DTE_BUCKETS:
        for er in ["C0_always_in", "C1_pullback_uptrend"]:
            for ex in EXIT_RULES:
                tr, _ = _simulate_config(
                    entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
                    spot_open, spot_close, signals, 1, dlabel, dtarget, dlo, dhi,
                    "50d_30d", er, ex, alpha=0.5, fee_per_leg=1.0, dd_mode="peak_to_trough",
                )
                meta = {
                    "group": "am_50d30d",
                    "settlement": "AM_NDX",
                    "spec": "50d_30d",
                    "dte_bucket": dlabel,
                    "entry_rule": er,
                    "exit_rule": ex,
                    "alpha": 0.5,
                    "fee_per_leg": 1.0,
                }
                am_rows.append(_summarize_trades(tr, meta))
                if not tr.empty:
                    all_core_trades.append(tr)

    # 3. Width check: PM_NDXP 50d_w300 on C0 across 3 DTE x 6 exits = 18 configs
    w300_rows = []
    for dlabel, dtarget, dlo, dhi in DTE_BUCKETS:
        for ex in EXIT_RULES:
            tr, _ = _simulate_config(
                entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
                spot_open, spot_close, signals, 0, dlabel, dtarget, dlo, dhi,
                "50d_w300", "C0_always_in", ex, alpha=0.5, fee_per_leg=1.0, dd_mode="peak_to_trough",
            )
            w300_rows.append(_summarize_trades(tr, {
                "group": "pm_w300_check", "settlement": "PM_NDXP", "spec": "50d_w300",
                "dte_bucket": dlabel, "entry_rule": "C0_always_in", "exit_rule": ex,
                "alpha": 0.5, "fee_per_leg": 1.0,
            }))

    # 4. Execution-slippage sensitivity (alpha=0 mid, 0.5, 1.0 full B/A) & entry-dip vs peak-to-trough DD check on PM C0 28DTE & 35_45DTE
    for dlabel, dtarget, dlo, dhi in DTE_BUCKETS:
        for ex in EXIT_RULES:
            for a, fee in [(0.0, 0.0), (1.0, 1.0)]:
                tr, _ = _simulate_config(
                    entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
                    spot_open, spot_close, signals, 0, dlabel, dtarget, dlo, dhi,
                    "50d_30d", "C0_always_in", ex, alpha=a, fee_per_leg=fee, dd_mode="peak_to_trough",
                )
                rows_sens.append(_summarize_trades(tr, {
                    "group": f"pm_slip_a{a}", "settlement": "PM_NDXP", "spec": "50d_30d",
                    "dte_bucket": dlabel, "entry_rule": "C0_always_in", "exit_rule": ex,
                    "alpha": a, "fee_per_leg": fee,
                }))
        # E3 entry-dip vs peak-to-trough comparison on C0
        tr_ed, _ = _simulate_config(
            entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
            spot_open, spot_close, signals, 0, dlabel, dtarget, dlo, dhi,
            "50d_30d", "C0_always_in", "E3_user_dd_upgrade", alpha=0.5, fee_per_leg=1.0, dd_mode="entry_dip",
        )
        rows_sens.append(_summarize_trades(tr_ed, {
            "group": "pm_e3_entry_dip", "settlement": "PM_NDXP", "spec": "50d_30d",
            "dte_bucket": dlabel, "entry_rule": "C0_always_in", "exit_rule": "E3_entry_dip",
            "alpha": 0.5, "fee_per_leg": 1.0,
        }))

    core_df = pd.DataFrame(rows_50)
    # Multiple testing across M=72 core PM_NDXP configs
    core_df["bh_q_net"] = _bh_adjust(core_df["p_net"].to_numpy())
    core_df["holm_p_net"] = _holm_adjust(core_df["p_net"].to_numpy())
    core_df["bh_q_mid"] = _bh_adjust(core_df["p_mid"].to_numpy())
    core_df["holm_p_mid"] = _holm_adjust(core_df["p_mid"].to_numpy())

    # DSR across M=72 using annualized per-trade Sharpe dispersion
    core_trades_df = pd.concat(all_core_trades, ignore_index=True)
    sr_std_72 = float(core_df["sr_fixed_ann"].std(ddof=1))
    dsr_list = []
    for _, r in core_df.iterrows():
        cid = f"PM_NDXP__{r['spec']}"  # match below
        sub = core_trades_df[
            (core_trades_df["settlement"] == "PM_NDXP")
            & (core_trades_df["spec"] == r["spec"])
            & (core_trades_df["dte_bucket"] == r["dte_bucket"])
            & (core_trades_df["entry_rule"] == r["entry_rule"])
            & (core_trades_df["exit_rule"] == r["exit_rule"])
        ]
        arr = sub["pnl_net"].to_numpy(dtype=float)
        tpy = max(len(arr) / 5.0, 1.0)
        _, dsr_p, _, _ = _deflated_sharpe_and_mintrl(arr, n_trials=len(core_df), sr_trials_std=sr_std_72, ann_factor=tpy)
        dsr_list.append(round(dsr_p, 4))
    core_df["dsr_net_m72"] = dsr_list

    am_df = pd.DataFrame(am_rows)
    valid_am = am_df[am_df["n_trades"] >= 6].copy()
    if not valid_am.empty:
        valid_am["bh_q_net"] = _bh_adjust(valid_am["p_net"].to_numpy())
        valid_am["holm_p_net"] = _holm_adjust(valid_am["p_net"].to_numpy())
    w300_df = pd.DataFrame(w300_rows)
    sens_df = pd.DataFrame(rows_sens)

    # Buy-and-hold NDX benchmark stats (2020-2024)
    ndx_r = spot["close"].pct_change().dropna()
    ndx_rf = feat.loc[ndx_r.index, "r_30d"].ffill().fillna(0.0) / 252.0
    ndx_ex = ndx_r - ndx_rf
    ndx_sr = float(ndx_ex.mean() / ndx_ex.std(ddof=1) * np.sqrt(252))

    # Save tables
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    core_df.to_csv(RESULTS_TABLES / "phase14_core_pm_metrics.csv", index=False)
    valid_am.to_csv(RESULTS_TABLES / "phase14_am_metrics.csv", index=False)
    w300_df.to_csv(RESULTS_TABLES / "phase14_pm_w300_metrics.csv", index=False)
    sens_df.to_csv(RESULTS_TABLES / "phase14_sensitivity.csv", index=False)
    core_trades_df.to_parquet(RESULTS_TABLES / "phase14_trades.parquet", index=False)

    # Exit-rule average summary across the 12 (3 DTE x 4 entries) core PM cells
    exit_agg = (
        core_df.groupby("exit_rule", sort=True)
        .agg(
            avg_trades=("n_trades", "mean"),
            avg_hold_td=("avg_hold_td", "mean"),
            avg_win_pct=("win_rate_pct", "mean"),
            avg_sum_net=("sum_net", "mean"),
            avg_sum_norm10k=("sum_norm10k", "mean"),
            avg_roi_net_pct=("mean_roi_net_pct", "mean"),
            avg_t_net=("t_net", "mean"),
            avg_sr_norm10k=("sr_norm10k_ann", "mean"),
            avg_sl_roi=("sl_mean_gross_roi_pct", "mean"),
            avg_is_net=("is_20_22_net", "mean"),
            avg_oos_net=("oos_23_24_net", "mean"),
        )
        .round(2)
        .reset_index()
    )
    entry_agg = (
        core_df.groupby("entry_rule", sort=True)
        .agg(
            avg_trades=("n_trades", "mean"),
            avg_time_in_mkt=("time_in_mkt_pct", "mean"),
            avg_win_pct=("win_rate_pct", "mean"),
            avg_sum_net=("sum_net", "mean"),
            avg_sum_norm10k=("sum_norm10k", "mean"),
            avg_roi_net_pct=("mean_roi_net_pct", "mean"),
            avg_t_net=("t_net", "mean"),
            avg_sr_norm10k=("sr_norm10k_ann", "mean"),
            avg_capm_r2=("capm_r2", "mean"),
            avg_dh_t=("dh_t_net", "mean"),
        )
        .round(2)
        .reset_index()
    )
    exit_agg.to_csv(RESULTS_TABLES / "phase14_exit_summary.csv", index=False)
    entry_agg.to_csv(RESULTS_TABLES / "phase14_entry_summary.csv", index=False)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_core_pm_configs": len(core_df),
        "n_am_configs": len(valid_am),
        "m72_sr_std_ann": round(sr_std_72, 3),
        "m72_raw_p05_net_pos": int(((core_df["p_net"] < 0.05) & (core_df["mean_net"] > 0)).sum()),
        "m72_bh_q05_net_pos": int(((core_df["bh_q_net"] < 0.05) & (core_df["mean_net"] > 0)).sum()),
        "m72_holm_p05_net_pos": int(((core_df["holm_p_net"] < 0.05) & (core_df["mean_net"] > 0)).sum()),
        "m72_dsr_gt_95": int((core_df["dsr_net_m72"] > 0.95).sum()),
        "m72_bh_q05_mid_pos": int(((core_df["bh_q_mid"] < 0.05) & (core_df["sum_mid"] > 0)).sum()),
        "ndx_excess_sharpe": round(ndx_sr, 3),
        "best_net_config": core_df.sort_values("sum_net", ascending=False).iloc[0][
            ["dte_bucket", "entry_rule", "exit_rule", "n_trades", "sum_net", "t_net", "bh_q_net", "dsr_net_m72", "capm_r2", "dh_t_net", "sr_norm10k_ann"]
        ].to_dict(),
    }
    (RESULTS_TABLES / "phase14_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== PHASE 14 COMPLETE ({summary['elapsed_seconds']}s) ===")
    print("Summary:", json.dumps(summary, indent=2))
    print("\n=== EXIT RULE AVERAGES (across 3 DTE x 4 entries, PM_NDXP 50d/30d, 50%+$1/leg) ===")
    print(exit_agg.to_string(index=False))
    print("\n=== ENTRY RULE AVERAGES (across 3 DTE x 6 exits, PM_NDXP 50d/30d, 50%+$1/leg) ===")
    print(entry_agg.to_string(index=False))
    print("\n=== TOP 10 CORE PM CONFIGS BY t_net (M=72) ===")
    scols = ["dte_bucket", "entry_rule", "exit_rule", "n_trades", "avg_hold_td", "win_rate_pct", "sum_net", "mean_roi_net_pct", "t_net", "bh_q_net", "dsr_net_m72", "capm_r2", "dh_t_net", "is_20_22_net", "oos_23_24_net"]
    print(core_df.sort_values("t_net", ascending=False)[scols].head(10).to_string(index=False))
    print("\n=== C0_always_in FULL EXIT LADDER BY DTE (PM_NDXP 50d/30d, 50%+$1/leg) ===")
    print(core_df[core_df["entry_rule"] == "C0_always_in"][scols].to_string(index=False))
    print("\n=== E3 PEAK-TO-TROUGH vs ENTRY-DIP COMPARISON (PM C0) ===")
    e3_cmp = pd.concat([
        core_df[(core_df["entry_rule"] == "C0_always_in") & (core_df["exit_rule"] == "E3_user_dd_upgrade")][["dte_bucket", "exit_rule", "n_trades", "sum_net", "win_rate_pct", "mean_roi_net_pct", "t_net"]],
        sens_df[sens_df["group"] == "pm_e3_entry_dip"][["dte_bucket", "exit_rule", "n_trades", "sum_net", "win_rate_pct", "mean_roi_net_pct", "t_net"]],
    ])
    print(e3_cmp.sort_values(["dte_bucket", "exit_rule"]).to_string(index=False))
    print("\n=== PM_NDXP 50d/30d MID vs 50%+$1 vs FULL B/A (C0 28DTE & 35_45DTE) ===")
    sl_cmp = pd.concat([
        sens_df[sens_df["group"].str.startswith("pm_slip_") & sens_df["dte_bucket"].isin(["28D", "35_45D"])],
        core_df[(core_df["entry_rule"] == "C0_always_in") & core_df["dte_bucket"].isin(["28D", "35_45D"])],
    ])
    print(sl_cmp.sort_values(["dte_bucket", "exit_rule", "alpha"])[["dte_bucket", "exit_rule", "alpha", "n_trades", "sum_net", "mean_roi_net_pct", "t_net"]].to_string(index=False))
    print("\n=== AM_NDX SEPARATE CHECK (C0_always_in, 35_45D, SOQ proxy) ===")
    am_cols = [c for c in scols if c in valid_am.columns]
    print(valid_am[(valid_am["entry_rule"] == "C0_always_in") & (valid_am["dte_bucket"] == "35_45D")][am_cols].to_string(index=False))


if __name__ == "__main__":
    main()
