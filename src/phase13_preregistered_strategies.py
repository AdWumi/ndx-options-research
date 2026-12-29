"""Phase 13 — Preregistered Delta-Hedged & Regime-Gated Hypotheses + 16:00/16:15 Mismatch Audit.

Uses a deliberately tiny preregistered family (M = 6 core hypotheses, ZERO grid search)
informed by Phases 8-12, with strict zero-lookahead entry signals, separate AM_NDX and
PM_NDXP evaluation, IS (2020-2022) vs OOS (2023-2024) splits, daily vs static delta
hedging (with 0 / 1 / 2 bp rebalance slippage), and BH/Holm/DSR adjustment.

Core preregistered family (M = 6):
  1. H1a_short_dh30_PM_NDXP        — Short ~30DTE ATM straddle (PM), daily delta-hedged (VRP harvest).
  2. H1b_short_dh30_AM_NDX         — Short ~30-45DTE ATM straddle (AM, SOQ proxy!), daily delta-hedged.
  3. H2a_cal_30_60_otm2_backw_AM   — Long +2% OTM 30/60 call calendar (AM) when is_term_inverted==True, daily DH.
  4. H2b_cal_30_60_otm2_backw_PM   — Long +2% OTM 30/60 call calendar (PM) when is_term_inverted==True, daily DH.
  5. H3_lowiv_bpc_30d_w300_PM      — Short ~30DTE 20d/w$300 bull put credit spread (PM) when iv_pct_rank_252d < 0.50.
  6. H4_long_1dte_straddle_dh_PM   — Long 1DTE->0DTE ATM straddle (PM), static entry-delta-hedged (+ 16:15 basis test!).

Diagnostics / unconditioned baselines are ALSO saved (excluded from the M=6 family test or clearly labeled)
so every gating rule is benchmarked cleanly against its ungated counterpart.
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

OPT_COLS = [
    "date", "exdate", "dte", "am_settlement", "cp_flag", "strike",
    "best_bid", "best_offer", "mid", "delta", "gamma", "vega", "theta",
    "impl_volatility", "forward_price_om", "flag_zero_bid", "flag_ask_le_bid",
]
MULT = 100.0


def _pick_strike(df: pd.DataFrame, target_strike: float, cp: str) -> pd.Series | None:
    sub = df[(df["cp_flag"] == cp) & df["delta"].notna() & (df["best_offer"] > df["best_bid"]) & (df["mid"] > 0)]
    if sub.empty:
        return None
    idx = (sub["strike"] - target_strike).abs().idxmin()
    return sub.loc[idx]


def _pick_delta(df: pd.DataFrame, target_delta: float, cp: str) -> pd.Series | None:
    sub = df[(df["cp_flag"] == cp) & df["delta"].notna() & (df["best_offer"] > df["best_bid"]) & (df["mid"] > 0)]
    if sub.empty:
        return None
    idx = (sub["delta"] - target_delta).abs().idxmin()
    return sub.loc[idx]


def _exec_px(bid: float, offer: float, side: int, alpha: float) -> float:
    """side=+1 buy (pay up toward offer), side=-1 sell (receive down toward bid)."""
    mid = 0.5 * (bid + offer)
    half = 0.5 * (offer - bid)
    return mid + side * alpha * half


def _intrinsic(cp: str, strike: float, settle: float) -> float:
    if cp == "C":
        return max(settle - strike, 0.0)
    return max(strike - settle, 0.0)


def _load_year_options(year: int) -> pd.DataFrame:
    """Load one calendar year of short/medium DTE options (dte <= 100) using predicate pushdown."""
    d0 = pd.Timestamp(f"{year}-01-01")
    d1 = pd.Timestamp(f"{year}-12-31")
    tbl = pq.read_table(
        DATA_PROCESSED / "option_prices.parquet",
        columns=OPT_COLS,
        filters=[("date", ">=", d0), ("date", "<=", d1), ("dte", ">=", 1), ("dte", "<=", 100)],
    )
    df = tbl.to_pandas()
    df = df[(df["best_offer"] >= df["best_bid"]) & (df["mid"] >= 0)].copy()
    return df


def _simulate_monthly_straddle_dh(
    all_opt_by_date: dict[pd.Timestamp, pd.DataFrame],
    trading_dates: list[pd.Timestamp],
    spot_open: dict[pd.Timestamp, float],
    spot_close: dict[pd.Timestamp, float],
    am_settlement: int,
    short: bool = True,
    dte_min: int = 21,
    dte_max: int = 45,
    sname: str = "",
) -> pd.DataFrame:
    """Non-overlapping monthly ~30DTE ATM straddle with BOTH static and daily delta hedging."""
    sign = -1 if short else 1
    rows = []
    # Monthly first trading day
    months = sorted({(d.year, d.month) for d in trading_dates})
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    for yr, mo in months:
        m_dates = [d for d in trading_dates if d.year == yr and d.month == mo]
        entry_date = m_dates[0]
        od = all_opt_by_date.get(entry_date)
        if od is None or od.empty:
            continue
        sub = od[(od["am_settlement"] == am_settlement) & od["dte"].between(dte_min, dte_max) & od["delta"].notna()]
        if sub.empty:
            continue
        # Target expiry closest to 30 DTE (or 35 DTE for AM)
        target_dte = 30.0 if am_settlement == 0 else 35.0
        exps = sub[["exdate", "dte"]].drop_duplicates()
        exdate = exps.iloc[(exps["dte"] - target_dte).abs().argmin()]["exdate"]
        if exdate not in date_to_idx:
            # Find first trading day >= exdate if holiday/mismatch
            cands = [d for d in trading_dates if d >= exdate]
            if not cands:
                continue
            exit_date = cands[0]
        else:
            exit_date = exdate
        if exit_date <= entry_date:
            continue

        chain = sub[sub["exdate"] == exdate]
        s0 = spot_close[entry_date]
        c0 = _pick_strike(chain, s0, "C")
        if c0 is None:
            continue
        k = float(c0["strike"])
        p_match = chain[(chain["cp_flag"] == "P") & (chain["strike"] == k) & chain["delta"].notna() & (chain["best_offer"] > chain["best_bid"])]
        if p_match.empty:
            continue
        p0 = p_match.iloc[0]

        settle = spot_open[exit_date] if am_settlement == 1 else spot_close[exit_date]
        c_exp = _intrinsic("C", k, settle)
        p_exp = _intrinsic("P", k, settle)

        # Option PnL at alpha = 0, 0.5, 1.0 (cash-settled at expiry -> 1 fee event per leg = 2*$1=$2)
        c_mid0, p_mid0 = float(c0["mid"]), float(p0["mid"])
        c_bid0, c_ask0 = float(c0["best_bid"]), float(c0["best_offer"])
        p_bid0, p_ask0 = float(p0["best_bid"]), float(p0["best_offer"])

        opt_pnl_mid = sign * ((c_exp - c_mid0) + (p_exp - p_mid0)) * MULT
        opt_pnl_50 = sign * ((c_exp - _exec_px(c_bid0, c_ask0, sign, 0.5)) + (p_exp - _exec_px(p_bid0, p_ask0, sign, 0.5))) * MULT
        opt_pnl_100 = sign * ((c_exp - _exec_px(c_bid0, c_ask0, sign, 1.0)) + (p_exp - _exec_px(p_bid0, p_ask0, sign, 1.0))) * MULT
        fee_opt = 2.0  # $1/leg open, $0 cash settlement

        # Static entry-delta hedge (shares = -net_option_delta_shares)
        d0_shares = sign * (float(c0["delta"]) + float(p0["delta"])) * MULT
        h0 = -d0_shares
        static_hedge_pnl = h0 * (settle - s0)

        # Daily delta-hedge path from entry_date to exit_date
        i0, i1 = date_to_idx[entry_date], date_to_idx[exit_date]
        h_curr = h0
        daily_hedge_pnl = 0.0
        hedge_notional_traded = abs(h0) * s0  # opening futures hedge
        missing_delta_days = 0
        prev_spot = s0

        for j in range(i0 + 1, i1 + 1):
            dt = trading_dates[j]
            is_last = (j == i1)
            st = settle if is_last else spot_close[dt]
            daily_hedge_pnl += h_curr * (st - prev_spot)
            if not is_last:
                od_t = all_opt_by_date.get(dt)
                new_d = None
                if od_t is not None and not od_t.empty:
                    ct = od_t[(od_t["am_settlement"] == am_settlement) & (od_t["exdate"] == exdate) & (od_t["strike"] == k)]
                    c_row = ct[(ct["cp_flag"] == "C") & ct["delta"].notna()]
                    p_row = ct[(ct["cp_flag"] == "P") & ct["delta"].notna()]
                    if not c_row.empty and not p_row.empty:
                        new_d = sign * (float(c_row["delta"].iloc[0]) + float(p_row["delta"].iloc[0])) * MULT
                if new_d is not None:
                    h_next = -new_d
                    hedge_notional_traded += abs(h_next - h_curr) * st
                    h_curr = h_next
                else:
                    missing_delta_days += 1
            else:
                hedge_notional_traded += abs(h_curr) * st  # close futures hedge at expiry
            prev_spot = st

        hedge_cost_1bp = hedge_notional_traded * 0.0001
        hedge_cost_2bp = hedge_notional_traded * 0.0002

        rows.append({
            "strategy_name": sname,
            "settlement": "AM_NDX" if am_settlement == 1 else "PM_NDXP",
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_dte": int(c0["dte"]),
            "holding_td": i1 - i0,
            "entry_spot": s0,
            "exit_spot": settle,
            "strike": k,
            "spot_ret_pct": (settle / s0 - 1.0) * 100.0,
            "entry_delta_usd_pt": round(d0_shares, 2),
            "entry_vega": round(sign * (float(c0["vega"]) + float(p0["vega"])), 2),
            "entry_iv": round(0.5 * (float(c0["impl_volatility"]) + float(p0["impl_volatility"])), 4),
            "opt_pnl_mid": opt_pnl_mid,
            "opt_pnl_50": opt_pnl_50 - fee_opt,
            "opt_pnl_100": opt_pnl_100 - fee_opt,
            "static_hedge_pnl": static_hedge_pnl,
            "daily_hedge_pnl": daily_hedge_pnl,
            "hedge_turnover_usd": hedge_notional_traded,
            "hedge_cost_1bp": hedge_cost_1bp,
            "hedge_cost_2bp": hedge_cost_2bp,
            "pnl_unhedged_mid": opt_pnl_mid,
            "pnl_static_dh_mid": opt_pnl_mid + static_hedge_pnl,
            "pnl_static_dh_50": opt_pnl_50 - fee_opt + static_hedge_pnl,
            "pnl_mid_gross": opt_pnl_mid + daily_hedge_pnl,
            "pnl_50_fee1": opt_pnl_50 - fee_opt + daily_hedge_pnl - hedge_cost_1bp,
            "pnl_50_fee1_h0": opt_pnl_50 - fee_opt + daily_hedge_pnl,
            "pnl_50_fee1_h2": opt_pnl_50 - fee_opt + daily_hedge_pnl - hedge_cost_2bp,
            "pnl_100_fee1": opt_pnl_100 - fee_opt + daily_hedge_pnl - hedge_cost_1bp,
            "missing_delta_days": missing_delta_days,
            "gate_active": True,
        })
    return pd.DataFrame(rows)


def _simulate_monthly_calendar_dh(
    all_opt_by_date: dict[pd.Timestamp, pd.DataFrame],
    trading_dates: list[pd.Timestamp],
    spot_open: dict[pd.Timestamp, float],
    spot_close: dict[pd.Timestamp, float],
    term_inverted: dict[pd.Timestamp, bool],
    am_settlement: int,
    otm_pct: float = 0.02,
    sname: str = "",
) -> pd.DataFrame:
    """Monthly long +2% OTM 30/60 call calendar with daily & static delta hedging + backwardation flag."""
    rows = []
    months = sorted({(d.year, d.month) for d in trading_dates})
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    f_min, f_max = (21, 55) if am_settlement == 1 else (21, 45)
    b_min, b_max = (50, 95) if am_settlement == 1 else (50, 80)

    for yr, mo in months:
        m_dates = [d for d in trading_dates if d.year == yr and d.month == mo]
        entry_date = m_dates[0]
        od = all_opt_by_date.get(entry_date)
        if od is None or od.empty:
            continue
        sub = od[(od["am_settlement"] == am_settlement) & (od["cp_flag"] == "C") & od["delta"].notna()]
        f_exps = sub[sub["dte"].between(f_min, f_max)][["exdate", "dte"]].drop_duplicates()
        if f_exps.empty:
            continue
        f_target = 35.0 if am_settlement == 1 else 30.0
        f_exp = f_exps.iloc[(f_exps["dte"] - f_target).abs().argmin()]["exdate"]
        f_dte = int(f_exps[f_exps["exdate"] == f_exp]["dte"].iloc[0])

        b_exps = sub[(sub["exdate"] > f_exp) & sub["dte"].between(b_min, b_max) & ((sub["dte"] - f_dte).between(20, 45))][["exdate", "dte"]].drop_duplicates()
        if b_exps.empty:
            continue
        b_exp = b_exps.iloc[(b_exps["dte"] - (f_dte + 30.0)).abs().argmin()]["exdate"]

        s0 = spot_close[entry_date]
        target_k = s0 * (1.0 + otm_pct)
        f_chain = sub[sub["exdate"] == f_exp]
        b_chain = sub[sub["exdate"] == b_exp]
        common_k = np.intersect1d(f_chain["strike"].unique(), b_chain["strike"].unique())
        if len(common_k) == 0:
            continue
        k = float(common_k[np.argmin(np.abs(common_k - target_k))])
        fr = f_chain[(f_chain["strike"] == k) & (f_chain["best_offer"] > f_chain["best_bid"])]
        br = b_chain[(b_chain["strike"] == k) & (b_chain["best_offer"] > b_chain["best_bid"])]
        if fr.empty or br.empty:
            continue
        f0, b0 = fr.iloc[0], br.iloc[0]

        cands = [d for d in trading_dates if d >= f_exp]
        if not cands:
            continue
        exit_date = cands[0]
        if exit_date <= entry_date:
            continue

        # Back leg exit quote on front expiry day!
        od_ex = all_opt_by_date.get(exit_date)
        if od_ex is None or od_ex.empty:
            continue
        b_ex = od_ex[(od_ex["am_settlement"] == am_settlement) & (od_ex["exdate"] == b_exp) & (od_ex["cp_flag"] == "C") & (od_ex["strike"] == k)]
        if b_ex.empty or b_ex["best_offer"].iloc[0] <= b_ex["best_bid"].iloc[0]:
            continue
        b_end = b_ex.iloc[0]

        settle = spot_open[exit_date] if am_settlement == 1 else spot_close[exit_date]
        f_exp_val = _intrinsic("C", k, settle)

        # Short front (-1), Long back (+1), close back at exit_date (-1) -> 3 fee events * $1 = $3
        fb0, fa0 = float(f0["best_bid"]), float(f0["best_offer"])
        bb0, ba0 = float(b0["best_bid"]), float(b0["best_offer"])
        bb1, ba1 = float(b_end["best_bid"]), float(b_end["best_offer"])
        opt_mid = ((float(b_end["mid"]) - float(b0["mid"])) - (f_exp_val - float(f0["mid"]))) * MULT
        opt_50 = ((_exec_px(bb1, ba1, -1, 0.5) - _exec_px(bb0, ba0, +1, 0.5)) - (f_exp_val - _exec_px(fb0, fa0, -1, 0.5))) * MULT
        opt_100 = ((_exec_px(bb1, ba1, -1, 1.0) - _exec_px(bb0, ba0, +1, 1.0)) - (f_exp_val - _exec_px(fb0, fa0, -1, 1.0))) * MULT
        fee_opt = 3.0

        d0_shares = (float(b0["delta"]) - float(f0["delta"])) * MULT
        h0 = -d0_shares
        static_hedge_pnl = h0 * (settle - s0)

        i0, i1 = date_to_idx[entry_date], date_to_idx[exit_date]
        h_curr = h0
        daily_hedge_pnl = 0.0
        hedge_notional = abs(h0) * s0
        prev_spot = s0
        miss = 0
        for j in range(i0 + 1, i1 + 1):
            dt = trading_dates[j]
            is_last = (j == i1)
            st = settle if is_last else spot_close[dt]
            daily_hedge_pnl += h_curr * (st - prev_spot)
            if not is_last:
                od_t = all_opt_by_date.get(dt)
                new_d = None
                if od_t is not None and not od_t.empty:
                    ct = od_t[(od_t["am_settlement"] == am_settlement) & (od_t["cp_flag"] == "C") & (od_t["strike"] == k) & od_t["delta"].notna()]
                    fr_t = ct[ct["exdate"] == f_exp]
                    br_t = ct[ct["exdate"] == b_exp]
                    if not fr_t.empty and not br_t.empty:
                        new_d = (float(br_t["delta"].iloc[0]) - float(fr_t["delta"].iloc[0])) * MULT
                if new_d is not None:
                    h_next = -new_d
                    hedge_notional += abs(h_next - h_curr) * st
                    h_curr = h_next
                else:
                    miss += 1
            else:
                hedge_notional += abs(h_curr) * st
            prev_spot = st

        hc1 = hedge_notional * 0.0001
        hc2 = hedge_notional * 0.0002
        is_inv = bool(term_inverted.get(entry_date, False))

        rows.append({
            "strategy_name": sname,
            "settlement": "AM_NDX" if am_settlement == 1 else "PM_NDXP",
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_dte": f_dte,
            "holding_td": i1 - i0,
            "entry_spot": s0,
            "exit_spot": settle,
            "strike": k,
            "spot_ret_pct": (settle / s0 - 1.0) * 100.0,
            "entry_delta_usd_pt": round(d0_shares, 2),
            "opt_pnl_mid": opt_mid,
            "opt_pnl_50": opt_50 - fee_opt,
            "opt_pnl_100": opt_100 - fee_opt,
            "static_hedge_pnl": static_hedge_pnl,
            "daily_hedge_pnl": daily_hedge_pnl,
            "hedge_cost_1bp": hc1,
            "hedge_cost_2bp": hc2,
            "pnl_unhedged_mid": opt_mid,
            "pnl_unhedged_50": opt_50 - fee_opt,
            "pnl_static_dh_mid": opt_mid + static_hedge_pnl,
            "pnl_static_dh_50": opt_50 - fee_opt + static_hedge_pnl,
            "pnl_mid_gross": opt_mid + daily_hedge_pnl,
            "pnl_50_fee1": opt_50 - fee_opt + daily_hedge_pnl - hc1,
            "pnl_50_fee1_h0": opt_50 - fee_opt + daily_hedge_pnl,
            "pnl_50_fee1_h2": opt_50 - fee_opt + daily_hedge_pnl - hc2,
            "pnl_100_fee1": opt_100 - fee_opt + daily_hedge_pnl - hc1,
            "missing_delta_days": miss,
            "gate_active": is_inv,
        })
    return pd.DataFrame(rows)


def _simulate_monthly_bpc_30d(
    all_opt_by_date: dict[pd.Timestamp, pd.DataFrame],
    trading_dates: list[pd.Timestamp],
    spot_close: dict[pd.Timestamp, float],
    iv_rank_map: dict[pd.Timestamp, float],
    width: float = 300.0,
    sname: str = "H3_bpc_30d_w300_PM_NDXP",
) -> pd.DataFrame:
    """Monthly PM_NDXP ~30DTE 20-delta / w=$300 bull put credit spread with trailing IV-rank flag."""
    rows = []
    months = sorted({(d.year, d.month) for d in trading_dates})
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    for yr, mo in months:
        m_dates = [d for d in trading_dates if d.year == yr and d.month == mo]
        entry_date = m_dates[0]
        od = all_opt_by_date.get(entry_date)
        if od is None or od.empty:
            continue
        sub = od[(od["am_settlement"] == 0) & od["dte"].between(21, 45) & (od["cp_flag"] == "P") & od["delta"].notna()]
        if sub.empty:
            continue
        exps = sub[["exdate", "dte"]].drop_duplicates()
        exdate = exps.iloc[(exps["dte"] - 30.0).abs().argmin()]["exdate"]
        cands = [d for d in trading_dates if d >= exdate]
        if not cands:
            continue
        exit_date = cands[0]
        if exit_date <= entry_date:
            continue

        chain = sub[sub["exdate"] == exdate]
        sp = _pick_delta(chain, -0.20, "P")
        if sp is None:
            continue
        sk = float(sp["strike"])
        lp_target = sk - width
        lp = _pick_strike(chain[chain["strike"] < sk], lp_target, "P")
        if lp is None:
            continue
        lk = float(lp["strike"])
        actual_w = sk - lk
        if actual_w < 100 or actual_w > 500:
            continue

        s0 = spot_close[entry_date]
        settle = spot_close[exit_date]
        sp_exp = _intrinsic("P", sk, settle)
        lp_exp = _intrinsic("P", lk, settle)

        # Short sp (-1), Long lp (+1); cash expiry -> $2 fee
        opt_mid = ((lp_exp - float(lp["mid"])) - (sp_exp - float(sp["mid"]))) * MULT
        opt_50 = ((lp_exp - _exec_px(float(lp["best_bid"]), float(lp["best_offer"]), +1, 0.5))
                  - (sp_exp - _exec_px(float(sp["best_bid"]), float(sp["best_offer"]), -1, 0.5))) * MULT
        opt_100 = ((lp_exp - _exec_px(float(lp["best_bid"]), float(lp["best_offer"]), +1, 1.0))
                   - (sp_exp - _exec_px(float(sp["best_bid"]), float(sp["best_offer"]), -1, 1.0))) * MULT
        fee_opt = 2.0

        d0_shares = (float(lp["delta"]) - float(sp["delta"])) * MULT
        static_hedge_pnl = -d0_shares * (settle - s0)
        ivr = iv_rank_map.get(entry_date, np.nan)
        gate_ok = bool(np.isfinite(ivr) and ivr < 0.50)

        rows.append({
            "strategy_name": sname,
            "settlement": "PM_NDXP",
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_dte": int(sp["dte"]),
            "holding_td": date_to_idx[exit_date] - date_to_idx[entry_date],
            "entry_spot": s0,
            "exit_spot": settle,
            "strike": sk,
            "actual_width": actual_w,
            "spot_ret_pct": (settle / s0 - 1.0) * 100.0,
            "entry_delta_usd_pt": round(d0_shares, 2),
            "iv_rank_252d": round(float(ivr), 3) if np.isfinite(ivr) else np.nan,
            "opt_pnl_mid": opt_mid,
            "opt_pnl_50": opt_50 - fee_opt,
            "opt_pnl_100": opt_100 - fee_opt,
            "static_hedge_pnl": static_hedge_pnl,
            "pnl_mid_gross": opt_mid,
            "pnl_50_fee1": opt_50 - fee_opt,
            "pnl_100_fee1": opt_100 - fee_opt,
            "pnl_static_dh_mid": opt_mid + static_hedge_pnl,
            "pnl_static_dh_50": opt_50 - fee_opt + static_hedge_pnl,
            "gate_active": gate_ok,
        })
    return pd.DataFrame(rows)


def _simulate_1dte_long_straddle_pm(
    all_opt_by_date: dict[pd.Timestamp, pd.DataFrame],
    trading_dates: list[pd.Timestamp],
    spot_close: dict[pd.Timestamp, float],
    pcp_basis_map: dict[pd.Timestamp, float],
) -> pd.DataFrame:
    """Every PM_NDXP 1DTE->0DTE session: Long ATM straddle, static entry-delta-hedged."""
    rows = []
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    for entry_date in trading_dates[:-1]:
        od = all_opt_by_date.get(entry_date)
        if od is None or od.empty:
            continue
        sub = od[(od["am_settlement"] == 0) & od["dte"].between(1, 4) & od["delta"].notna()]
        if sub.empty:
            continue
        min_dte = int(sub["dte"].min())
        chain = sub[sub["dte"] == min_dte]
        exdate = chain["exdate"].iloc[0]
        if exdate not in date_to_idx:
            continue
        exit_date = exdate
        s0 = spot_close[entry_date]
        c0 = _pick_strike(chain, s0, "C")
        if c0 is None:
            continue
        k = float(c0["strike"])
        p_match = chain[(chain["cp_flag"] == "P") & (chain["strike"] == k) & chain["delta"].notna() & (chain["best_offer"] > chain["best_bid"])]
        if p_match.empty:
            continue
        p0 = p_match.iloc[0]

        settle = spot_close[exit_date]
        c_exp = _intrinsic("C", k, settle)
        p_exp = _intrinsic("P", k, settle)

        c_mid0, p_mid0 = float(c0["mid"]), float(p0["mid"])
        opt_mid = ((c_exp - c_mid0) + (p_exp - p_mid0)) * MULT
        opt_50 = ((c_exp - _exec_px(float(c0["best_bid"]), float(c0["best_offer"]), +1, 0.5))
                  + (p_exp - _exec_px(float(p0["best_bid"]), float(p0["best_offer"]), +1, 0.5))) * MULT
        opt_100 = ((c_exp - _exec_px(float(c0["best_bid"]), float(c0["best_offer"]), +1, 1.0))
                   + (p_exp - _exec_px(float(p0["best_bid"]), float(p0["best_offer"]), +1, 1.0))) * MULT
        fee_opt = 2.0

        # Static entry delta hedge (using OptionMetrics delta)
        d0_shares = (float(c0["delta"]) + float(p0["delta"])) * MULT
        static_hedge_pnl = -d0_shares * (settle - s0)
        # Also compute 16:15 PCP-implied forward spot move (check if EOD edge comes from 16:00->16:15!)
        basis_bps = pcp_basis_map.get(entry_date, np.nan)
        f_pcp = s0 * (1.0 + basis_bps / 10000.0) if np.isfinite(basis_bps) else np.nan

        rows.append({
            "strategy_name": "H4_long_1dte_straddle_dh_PM_NDXP",
            "settlement": "PM_NDXP",
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_dte": min_dte,
            "holding_td": date_to_idx[exit_date] - date_to_idx[entry_date],
            "entry_spot": s0,
            "exit_spot": settle,
            "strike": k,
            "spot_ret_pct": (settle / s0 - 1.0) * 100.0,
            "entry_delta_usd_pt": round(d0_shares, 2),
            "opt_pnl_mid": opt_mid,
            "opt_pnl_50": opt_50 - fee_opt,
            "opt_pnl_100": opt_100 - fee_opt,
            "static_hedge_pnl": static_hedge_pnl,
            "pnl_unhedged_mid": opt_mid,
            "pnl_mid_gross": opt_mid + static_hedge_pnl,
            "pnl_50_fee1": opt_50 - fee_opt + static_hedge_pnl,
            "pnl_100_fee1": opt_100 - fee_opt + static_hedge_pnl,
            "pcp_1615_basis_bps": round(float(basis_bps), 2) if np.isfinite(basis_bps) else np.nan,
            "abs_pcp_basis_bps": round(abs(float(basis_bps)), 2) if np.isfinite(basis_bps) else np.nan,
            "strike_err_vs_pcp_bps": round((k / f_pcp - 1.0) * 10000.0, 2) if np.isfinite(f_pcp) else np.nan,
            "gate_active": True,
        })
    return pd.DataFrame(rows)


def _summarize_df(df: pd.DataFrame, label: str, settlement: str, in_prereg: bool, lags: int = 0) -> dict:
    mid = df["pnl_mid_gross"].to_numpy(dtype=float)
    p50 = df["pnl_50_fee1"].to_numpy(dtype=float)
    p100 = df["pnl_100_fee1"].to_numpy(dtype=float)
    r_s = df["spot_ret_pct"].to_numpy(dtype=float) / 100.0

    m_mid, t_mid, pv_mid = _hac_tstat(mid, lags=lags)
    m_50, t_50, pv_50 = _hac_tstat(p50, lags=lags)
    m_100, t_100, pv_100 = _hac_tstat(p100, lags=lags)

    # CAPM R^2 check on hedged PnL vs spot return
    if len(mid) >= 8 and np.std(r_s) > 1e-10:
        capm = sm.OLS(mid, sm.add_constant(r_s)).fit(cov_type="HAC" if lags else "HC3", cov_kwds={"maxlags": lags} if lags else {})
        r2, capm_t = float(capm.rsquared), float(capm.tvalues[0])
    else:
        r2, capm_t = np.nan, np.nan

    is_m = pd.to_datetime(df["entry_date"]).dt.year <= 2022
    oos_m = pd.to_datetime(df["entry_date"]).dt.year >= 2023

    # Annualized per-trade Sharpe (using trades/year = len / 5.0)
    tpy = max(len(df) / 5.0, 1.0)
    sr50 = (float(np.mean(p50)) / float(np.std(p50, ddof=1)) * np.sqrt(tpy)) if (len(p50) > 4 and np.std(p50, ddof=1) > 1e-9) else 0.0
    sr_mid = (float(np.mean(mid)) / float(np.std(mid, ddof=1)) * np.sqrt(tpy)) if (len(mid) > 4 and np.std(mid, ddof=1) > 1e-9) else 0.0

    return {
        "hypothesis": label,
        "settlement": settlement,
        "in_m6_family": in_prereg,
        "n_trades": int(len(df)),
        "mid_sum": round(float(mid.sum()), 0),
        "p50_sum": round(float(p50.sum()), 0),
        "p100_sum": round(float(p100.sum()), 0),
        "mean_mid": round(m_mid, 1),
        "mean_50": round(m_50, 1),
        "mean_100": round(m_100, 1),
        "win_pct_50": round(100.0 * float((p50 > 0).mean()), 1) if len(p50) else 0.0,
        "t_mid": round(t_mid, 3),
        "p_mid": float(pv_mid),
        "t_50": round(t_50, 3),
        "p_50": float(pv_50),
        "t_100": round(t_100, 3),
        "p_100": float(pv_100),
        "capm_r2_mid": round(r2, 3) if np.isfinite(r2) else None,
        "capm_t_mid": round(capm_t, 2) if np.isfinite(capm_t) else None,
        "sr_mid_ann": round(sr_mid, 3),
        "sr_50_ann": round(sr50, 3),
        "is_20_22_mid": round(float(mid[is_m].sum()), 0) if is_m.any() else 0.0,
        "oos_23_24_mid": round(float(mid[oos_m].sum()), 0) if oos_m.any() else 0.0,
        "is_20_22_50": round(float(p50[is_m].sum()), 0) if is_m.any() else 0.0,
        "oos_23_24_50": round(float(p50[oos_m].sum()), 0) if oos_m.any() else 0.0,
    }


def main() -> None:
    t0 = time.time()
    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)
    pcp = pd.read_parquet(RESULTS_TABLES / "phase13_pcp_1615_basis.parquet")

    trading_dates = list(pd.to_datetime(spot["date"]))
    spot_open = dict(zip(pd.to_datetime(spot["date"]), spot["open"].astype(float)))
    spot_close = dict(zip(pd.to_datetime(spot["date"]), spot["close"].astype(float)))
    term_inv = dict(zip(pd.to_datetime(feat["date"]), feat["is_term_inverted"].fillna(False).astype(bool)))
    iv_rank = dict(zip(pd.to_datetime(feat["date"]), feat["iv_30d_pct_rank_252d"].astype(float)))
    pcp_map = dict(zip(pd.to_datetime(pcp["date"]), pcp["pcp_vs_om_bps"].astype(float)))

    # Stream one year at a time into a compact dictionary filtered to the exact dates/exdates we need?
    # Better: keep 2020-2024 monthly-straddle/calendar/bpc/1dte rows cleanly — ~1.5-2M rows/year total across dte<=100.
    # Let's store per-year? Actually calendars span Dec->Jan/Feb! So store a compact subset of strikes/expiries OR
    # read dte<=100 for 2020-2024 filtered ONLY to needed rows (delta notna & mid>0) — ~200 MB RAM total!
    print("Loading filtered option chains (2020-2024, dte<=100, non-null delta) by year...")
    opt_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    total_rows = 0
    for yr in range(2020, 2025):
        ydf = _load_year_options(yr)
        # Keep only rows within +/- 15% of spot_close (covers ATM, +2% OTM, 20d put, -$300 wing comfortably!)
        s_map = ydf["date"].map(spot_close)
        keep = ydf["strike"].between(s_map * 0.80, s_map * 1.15) & ydf["delta"].notna() & (ydf["best_offer"] > ydf["best_bid"])
        ydf = ydf.loc[keep].copy()
        total_rows += len(ydf)
        for dt, grp in ydf.groupby("date", sort=False):
            opt_by_date[pd.Timestamp(dt)] = grp
        print(f"  {yr}: kept {len(ydf):,} near-spot option rows")
    print(f"Total cached rows: {total_rows:,} ({time.time() - t0:.1f}s)")

    # Run all 6 preregistered strategies (+ ungated baselines for H2/H3 comparison)
    h1a = _simulate_monthly_straddle_dh(opt_by_date, trading_dates, spot_open, spot_close, am_settlement=0, short=True, dte_min=21, dte_max=45, sname="H1a_short_dh30_PM_NDXP")
    h1b = _simulate_monthly_straddle_dh(opt_by_date, trading_dates, spot_open, spot_close, am_settlement=1, short=True, dte_min=21, dte_max=55, sname="H1b_short_dh30_AM_NDX")
    h2a_all = _simulate_monthly_calendar_dh(opt_by_date, trading_dates, spot_open, spot_close, term_inv, am_settlement=1, otm_pct=0.02, sname="H2a_cal_30_60_otm2_AM_NDX")
    h2b_all = _simulate_monthly_calendar_dh(opt_by_date, trading_dates, spot_open, spot_close, term_inv, am_settlement=0, otm_pct=0.02, sname="H2b_cal_30_60_otm2_PM_NDXP")
    h3_all = _simulate_monthly_bpc_30d(opt_by_date, trading_dates, spot_close, iv_rank, width=300.0, sname="H3_bpc_30d_w300_PM_NDXP")
    h4 = _simulate_1dte_long_straddle_pm(opt_by_date, trading_dates, spot_close, pcp_map)

    h2a_g = h2a_all[h2a_all["gate_active"]].copy()
    h2b_g = h2b_all[h2b_all["gate_active"]].copy()
    h3_g = h3_all[h3_all["gate_active"]].copy()

    # Build summary table: M = 6 preregistered hypotheses + ungated baselines + static/unhedged checks
    rows = [
        _summarize_df(h1a, "H1a_short_dh30_PM_NDXP", "PM_NDXP", True, lags=0),
        _summarize_df(h1b, "H1b_short_dh30_AM_NDX", "AM_NDX", True, lags=0),
        _summarize_df(h2a_g, "H2a_cal_30_60_otm2_backw_AM", "AM_NDX", True, lags=0),
        _summarize_df(h2b_g, "H2b_cal_30_60_otm2_backw_PM", "PM_NDXP", True, lags=0),
        _summarize_df(h3_g, "H3_lowiv_bpc_30d_w300_PM", "PM_NDXP", True, lags=0),
        _summarize_df(h4, "H4_long_1dte_straddle_dh_PM", "PM_NDXP", True, lags=2),
        # Ungated / comparison baselines (NOT in M=6 multiple-test family)
        _summarize_df(h2a_all, "BASE_cal_30_60_otm2_all_AM", "AM_NDX", False, lags=0),
        _summarize_df(h2b_all, "BASE_cal_30_60_otm2_all_PM", "PM_NDXP", False, lags=0),
        _summarize_df(h3_all, "BASE_bpc_30d_w300_all_PM", "PM_NDXP", False, lags=0),
        _summarize_df(h2a_all[~h2a_all["gate_active"]], "CONT_cal_30_60_otm2_contango_AM", "AM_NDX", False, lags=0),
        _summarize_df(h2b_all[~h2b_all["gate_active"]], "CONT_cal_30_60_otm2_contango_PM", "PM_NDXP", False, lags=0),
        _summarize_df(h3_all[~h3_all["gate_active"]], "HIGH_bpc_30d_w300_highiv_PM", "PM_NDXP", False, lags=0),
    ]
    res_df = pd.DataFrame(rows)

    # Apply BH FDR, Holm FWER, and DSR strictly across the M=6 preregistered family
    m6_mask = res_df["in_m6_family"]
    res_df["bh_q_mid_m6"] = np.nan
    res_df["holm_p_mid_m6"] = np.nan
    res_df["bh_q_50_m6"] = np.nan
    res_df["holm_p_50_m6"] = np.nan
    res_df.loc[m6_mask, "bh_q_mid_m6"] = _bh_adjust(res_df.loc[m6_mask, "p_mid"].to_numpy())
    res_df.loc[m6_mask, "holm_p_mid_m6"] = _holm_adjust(res_df.loc[m6_mask, "p_mid"].to_numpy())
    res_df.loc[m6_mask, "bh_q_50_m6"] = _bh_adjust(res_df.loc[m6_mask, "p_50"].to_numpy())
    res_df.loc[m6_mask, "holm_p_50_m6"] = _holm_adjust(res_df.loc[m6_mask, "p_50"].to_numpy())

    # DSR across M=6 using observed per-trade annualized SR dispersion of the 6 preregistered hypotheses
    m6_sr_std = float(res_df.loc[m6_mask, "sr_50_ann"].std(ddof=1))
    dsr_vals = []
    for _, r in res_df.iterrows():
        if not r["in_m6_family"]:
            dsr_vals.append(None)
            continue
        tmap = {
            "H1a_short_dh30_PM_NDXP": h1a["pnl_50_fee1"].to_numpy(),
            "H1b_short_dh30_AM_NDX": h1b["pnl_50_fee1"].to_numpy(),
            "H2a_cal_30_60_otm2_backw_AM": h2a_g["pnl_50_fee1"].to_numpy(),
            "H2b_cal_30_60_otm2_backw_PM": h2b_g["pnl_50_fee1"].to_numpy(),
            "H3_lowiv_bpc_30d_w300_PM": h3_g["pnl_50_fee1"].to_numpy(),
            "H4_long_1dte_straddle_dh_PM": h4["pnl_50_fee1"].to_numpy(),
        }
        arr = tmap[r["hypothesis"]]
        tpy = max(len(arr) / 5.0, 1.0)
        _, dsr_p, _, _ = _deflated_sharpe_and_mintrl(arr, n_trials=6, sr_trials_std=m6_sr_std, ann_factor=tpy)
        dsr_vals.append(round(dsr_p, 4))
    res_df["dsr_50_m6"] = dsr_vals

    # === 16:00 vs 16:15 ET TIMESTAMP MISMATCH AUDIT ON H4 (1DTE LONG STRADDLE) ===
    h4_ok = h4.dropna(subset=["abs_pcp_basis_bps"]).copy()
    h4_ok["basis_bucket"] = pd.cut(
        h4_ok["abs_pcp_basis_bps"],
        bins=[-0.01, 5.0, 10.0, 1000.0],
        labels=["low_0_5bps", "mid_5_10bps", "high_gt10bps"],
    )
    h4_basis_rows = []
    for bkt, grp in h4_ok.groupby("basis_bucket", observed=True):
        m_mid, t_mid, _ = _hac_tstat(grp["pnl_mid_gross"].to_numpy(), lags=2)
        m_50, t_50, _ = _hac_tstat(grp["pnl_50_fee1"].to_numpy(), lags=2)
        h4_basis_rows.append({
            "basis_bucket": str(bkt),
            "n_days": int(len(grp)),
            "mean_abs_bps": round(float(grp["abs_pcp_basis_bps"].mean()), 2),
            "mean_mid_dh": round(m_mid, 1),
            "t_mid_dh": round(t_mid, 2),
            "mean_50_dh": round(m_50, 1),
            "t_50_dh": round(t_50, 2),
            "sum_mid_dh": round(float(grp["pnl_mid_gross"].sum()), 0),
            "sum_50_dh": round(float(grp["pnl_50_fee1"].sum()), 0),
        })
    h4_basis_df = pd.DataFrame(h4_basis_rows)
    r_h4, p_h4 = stats.pearsonr(h4_ok["abs_pcp_basis_bps"], h4_ok["pnl_mid_gross"])
    m_h4_reg = sm.OLS(h4_ok["pnl_mid_gross"], sm.add_constant(h4_ok["abs_pcp_basis_bps"])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

    # Daily DH hedge-slippage sensitivity table (0 / 1 / 2 bp + static DH)
    dh_sens_rows = []
    for name, df in [
        ("H1a_short_dh30_PM_NDXP", h1a),
        ("H1b_short_dh30_AM_NDX", h1b),
        ("H2a_cal_30_60_otm2_backw_AM", h2a_g),
        ("H2b_cal_30_60_otm2_backw_PM", h2b_g),
    ]:
        dh_sens_rows.append({
            "hypothesis": name,
            "n": len(df),
            "unhedged_mid_sum": round(float(df["pnl_unhedged_mid"].sum()), 0),
            "static_dh_mid_sum": round(float(df["pnl_static_dh_mid"].sum()), 0),
            "daily_dh_mid_sum": round(float(df["pnl_mid_gross"].sum()), 0),
            "daily_dh_50_h0bp": round(float(df["pnl_50_fee1_h0"].sum()), 0),
            "daily_dh_50_h1bp": round(float(df["pnl_50_fee1"].sum()), 0),
            "daily_dh_50_h2bp": round(float(df["pnl_50_fee1_h2"].sum()), 0),
            "avg_missing_delta_days": round(float(df["missing_delta_days"].mean()), 2),
        })
    dh_sens_df = pd.DataFrame(dh_sens_rows)

    # Save all trade logs & summary tables
    all_trades = pd.concat([
        h1a.assign(trade_set="H1a_short_dh30_PM_NDXP"),
        h1b.assign(trade_set="H1b_short_dh30_AM_NDX"),
        h2a_all.assign(trade_set="H2a_cal_30_60_otm2_AM_NDX"),
        h2b_all.assign(trade_set="H2b_cal_30_60_otm2_PM_NDXP"),
        h3_all.assign(trade_set="H3_bpc_30d_w300_PM_NDXP"),
        h4.assign(trade_set="H4_long_1dte_straddle_dh_PM_NDXP"),
    ], ignore_index=True)

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(RESULTS_TABLES / "phase13_results.csv", index=False)
    dh_sens_df.to_csv(RESULTS_TABLES / "phase13_hedge_sensitivity.csv", index=False)
    h4_basis_df.to_csv(RESULTS_TABLES / "phase13_h4_basis_audit.csv", index=False)
    all_trades.to_parquet(RESULTS_TABLES / "phase13_trades.parquet", index=False)

    # 16:00 vs 16:15 summary metrics
    b = pcp["pcp_vs_om_bps"].dropna()
    r_ov, p_ov = stats.pearsonr(pcp.dropna(subset=["pcp_vs_om_bps", "next_ov_bps"])["pcp_vs_om_bps"],
                                pcp.dropna(subset=["pcp_vs_om_bps", "next_ov_bps"])["next_ov_bps"])
    m_ov = sm.OLS(pcp.dropna(subset=["pcp_vs_om_bps", "next_ov_bps"])["next_ov_bps"],
                  sm.add_constant(pcp.dropna(subset=["pcp_vs_om_bps", "next_ov_bps"])["pcp_vs_om_bps"])).fit(cov_type="HC3")

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "m6_sr_trials_std_ann": round(m6_sr_std, 3),
        "m6_survivors_bh_mid_pos": int(((res_df["in_m6_family"]) & (res_df["bh_q_mid_m6"] < 0.05) & (res_df["mean_mid"] > 0)).sum()),
        "m6_survivors_bh_50_pos": int(((res_df["in_m6_family"]) & (res_df["bh_q_50_m6"] < 0.05) & (res_df["mean_50"] > 0)).sum()),
        "m6_survivors_dsr_95": int(((res_df["in_m6_family"]) & (res_df["dsr_50_m6"].fillna(0) > 0.95)).sum()),
        "pcp_1615_vs_1600_audit": {
            "n_days": int(len(b)),
            "std_bps": round(float(b.std()), 2),
            "median_abs_bps": round(float(b.abs().median()), 2),
            "p95_abs_bps": round(float(b.abs().quantile(0.95)), 2),
            "max_abs_bps": round(float(b.abs().max()), 2),
            "pct_gt_5bps": round(float((b.abs() > 5.0).mean() * 100.0), 1),
            "pct_gt_10bps": round(float((b.abs() > 10.0).mean() * 100.0), 1),
            "corr_next_overnight_r": round(float(r_ov), 3),
            "corr_next_overnight_p": float(f"{p_ov:.2e}"),
            "beta_next_overnight": round(float(m_ov.params.iloc[1]), 3),
            "h4_abs_basis_corr_r": round(float(r_h4), 3),
            "h4_abs_basis_corr_p": float(f"{p_h4:.2e}"),
            "h4_abs_basis_slope_usd_per_bp": round(float(m_h4_reg.params.iloc[1]), 1),
            "h4_abs_basis_t": round(float(m_h4_reg.tvalues.iloc[1]), 2),
        },
        "soq_external_data_note": (
            "No free bulk historical CSV of 2020-2024 Nasdaq-100 AM settlement (SOQ / NOOP) values is available "
            "outside paid/licensed portals (Cboe DataShop, OCC historical expiration files, or Nasdaq GIW). "
            "All AM_NDX results remain flagged as spot_open SOQ-proxy."
        ),
    }
    (RESULTS_TABLES / "phase13_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== PHASE 13 COMPLETE ({summary['elapsed_seconds']}s) ===")
    pcols = ["hypothesis", "settlement", "n_trades", "mid_sum", "p50_sum", "t_mid", "t_50", "bh_q_50_m6", "holm_p_50_m6", "dsr_50_m6", "capm_r2_mid", "is_20_22_50", "oos_23_24_50"]
    print(res_df[pcols].to_string(index=False))
    print("\n=== DAILY VS STATIC DELTA-HEDGE SENSITIVITY ===")
    print(dh_sens_df.to_string(index=False))
    print("\n=== H4 (1DTE LONG STRADDLE) BY |16:15 PCP - 16:00 OM| BASIS BUCKET ===")
    print(h4_basis_df.to_string(index=False))
    print("\nSummary JSON:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
