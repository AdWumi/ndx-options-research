"""Phase 11b — Extended Iron Condor widths ($400, $500) & Long Call Calendar suite.

Strictly separates AM_NDX (am_settlement=1) and PM_NDXP (am_settlement=0), uses
zero-lookahead rules, and fills strictly at original quotes (buy ask, sell bid).

Includes:
1. $400 & $500 Iron Condors (+ BPC/BCC $400/$500 controls):
   - PM_NDXP 1DTE -> 0DTE full session (940 sessions, hold to close expiry)
   - AM_NDX overnight-gap-only ±1% OTM (60 monthly 3rd-Friday events, SOQ proxy)
   - Monthly ~30DTE Iron Condors (both AM_NDX & PM_NDXP, min_dte=7, PT+50%/SL-200%)
2. Long Call Calendar Spreads (comprehensive matrix):
   - PM_NDXP 1DTE/7DTE ATM, 1DTE/30DTE ATM (hold to front expiry, partial-leg settle)
   - PM_NDXP 7DTE/30DTE ATM (weekly), 14DTE/45DTE ATM (biweekly)
   - Monthly AM_NDX & PM_NDXP: 30/60 ATM (PT/SL vs hold-to-min_dte=3),
     30/60 +2% OTM (drift-aligned), 30/90 ATM, 60/90 ATM
3. Slippage sensitivity (alpha in {0%, 25%, 50%, 75%, 100%} + $1/leg fee),
   trailing-feature conditioning (term structure contango vs backwardation,
   vol regime, IV rank, trend), and IS (2020-2022) vs OOS (2023-2024) checks.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import stats

from src.backtest import (
    BacktestEngine,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    SizingRules,
)
from src.backtest.engine import REQUIRED_OPTION_COLUMNS
from src.backtest.models import CapitalRules, StrategySpec, settlement_label
from src.backtest.strategies import (
    OptionStrategy,
    SelectedLegCandidate,
    TradeProposal,
    _build_proposal,
    _expiration_doc,
    _filter_tradable_quotes,
    _pick_expiry,
    _reference_forward,
)
from src.data_loading import PROCESSED_FILES, RESULTS_TABLES, load_daily_features, load_processed
from src.phase10_0dte_widths import (
    INITIAL_CAPITAL,
    NextDayIronCondor,
    NextDayMoneynessCondorAM,
    NextDayVerticalSpread,
    _summarize_width_run,
)
from src.backtest import IronCondorStrategy

FEE_PER_LEG = 1.00
ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)


class FlexibleCallCalendar(OptionStrategy):
    """Long back-month + short front-month call calendar with OTM offset & next-TD option."""

    def __init__(
        self,
        am_settlement: int,
        name: str,
        front_min: int,
        front_max: int,
        front_target: int,
        back_min: int,
        back_max: int,
        back_target: int,
        min_dte_gap: int = 20,
        otm_pct: float = 0.0,
        next_td_map: Optional[dict[pd.Timestamp, pd.Timestamp]] = None,
        entry: Optional[EntryRules] = None,
        exit: Optional[ExitRules] = None,
        max_rel_spread: Optional[float] = 1.0,
        initial_capital: float = INITIAL_CAPITAL,
    ) -> None:
        self.otm_pct = float(otm_pct)
        self._next_td_map = next_td_map
        spec = StrategySpec(
            name=name,
            strategy_type="call_calendar",
            am_settlement=am_settlement,  # type: ignore[arg-type]
            description=(
                f"Long call calendar {front_target}d/{back_target}d "
                f"({settlement_label(am_settlement)}, otm={otm_pct:+.1%})"
            ),
            entry=entry or EntryRules(frequency="monthly", max_concurrent_positions=1),
            selection=ContractSelectionRules(
                target_dte=front_target,
                min_dte=front_min,
                max_dte=front_max,
                back_target_dte=back_target,
                back_min_dte=back_min,
                back_max_dte=back_max,
                min_dte_gap=min_dte_gap,
                cp_flag="C",
                require_positive_bid=True,
                require_valid_spread=True,
                require_non_null_iv=True,
                max_rel_spread=max_rel_spread,
            ),
            exit=exit
            or ExitRules(
                profit_target_pct=0.35,
                profit_target_basis="debit",
                stop_loss_pct=0.40,
                stop_loss_basis="debit",
                min_dte=3,
                close_back_on_front_expiry=True,
            ),
            sizing=SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=0.0,
                capital_formula="max(back_ask - front_bid, 0) * 100 * qty [Reg-T debit calendar]",
                expiration_rule=_expiration_doc(am_settlement, is_calendar=True),
            ),
            extra_params={"otm_pct": otm_pct},
        )
        super().__init__(spec)

    def select_trade(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> tuple[Optional[TradeProposal], str]:
        sel = self.spec.selection
        elig = _filter_tradable_quotes(chain_df, sel)
        elig = elig[elig["cp_flag"] == "C"]
        if elig.empty:
            return None, "no_eligible_contracts"

        if self._next_td_map is not None:
            nxt = self._next_td_map.get(date)
            if nxt is None:
                return None, "no_next_trading_day"
            front_df = elig[elig["exdate"] == nxt]
            if front_df.empty:
                return None, "no_front_expiry"
            front_ex = nxt
        else:
            front_ex = _pick_expiry(elig, sel.min_dte, sel.max_dte, sel.target_dte)
            if front_ex is None:
                return None, "no_front_expiry"
            front_df = elig[elig["exdate"] == front_ex]

        front_dte = int(front_df["dte"].iloc[0])
        b_min = max(sel.back_min_dte or (front_dte + sel.min_dte_gap), front_dte + sel.min_dte_gap)
        b_max = sel.back_max_dte or (b_min + 40)
        b_tgt = sel.back_target_dte or (front_dte + 30)
        back_ex = _pick_expiry(elig[elig["exdate"] > front_ex], b_min, b_max, b_tgt)
        if back_ex is None:
            return None, "no_back_expiry"

        back_df = elig[elig["exdate"] == back_ex]
        common_strikes = np.intersect1d(
            front_df["strike"].to_numpy(), back_df["strike"].to_numpy()
        )
        if len(common_strikes) == 0:
            return None, "no_common_calendar_strike"

        fwd = _reference_forward(front_df, daily_row)
        target_k = fwd * (1.0 + self.otm_pct)
        k_pick = float(common_strikes[int(np.argmin(np.abs(common_strikes - target_k)))])
        f_row = front_df[front_df["strike"] == k_pick].iloc[0]
        b_row = back_df[back_df["strike"] == k_pick].iloc[0]

        net_debit = float(b_row["best_offer"] - f_row["best_bid"])
        if net_debit <= 0.0:
            return None, "non_positive_debit"
        mult = int(f_row["contract_size"])
        cap = net_debit * mult
        legs = [
            SelectedLegCandidate(f_row, -1, "front"),
            SelectedLegCandidate(b_row, +1, "back"),
        ]
        return _build_proposal(legs, cap, 0.0, cap, None), "ok"


def _iter_filtered_days(am_settlement: int, max_dte: int = 120):
    """Stream ndx_options_research.parquet filtered to one settlement & dte <= max_dte."""
    dset = ds.dataset(PROCESSED_FILES["ndx_options_research"], format="parquet")
    use_cols = [c for c in REQUIRED_OPTION_COLUMNS if c in set(dset.schema.names)]
    flt = (ds.field("am_settlement") == int(am_settlement)) & (ds.field("dte") <= int(max_dte))
    scanner = dset.scanner(columns=use_cols, filter=flt, batch_size=250_000)
    carry: Optional[pd.DataFrame] = None
    last_yielded: Optional[pd.Timestamp] = None
    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        df = batch.to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
            carry = None
        max_dt = df["date"].max()
        is_last = df["date"] == max_dt
        carry = df.loc[is_last].copy()
        ready = df.loc[~is_last]
        if not ready.empty:
            for dt, g in ready.groupby("date", sort=True):
                ts = pd.Timestamp(dt)
                if last_yielded is not None and ts < last_yielded:
                    raise RuntimeError(f"Unsorted stream: {ts} < {last_yielded}")
                last_yielded = ts
                yield ts, g
    if carry is not None and not carry.empty:
        for dt, g in carry.groupby("date", sort=True):
            yield pd.Timestamp(dt), g


def _tstat(s: pd.Series) -> tuple[float, float]:
    vals = s.dropna().to_numpy(dtype=float)
    if len(vals) < 5:
        return 0.0, 1.0
    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-12:
        return 0.0, 1.0
    t = float(np.mean(vals) / (sd / np.sqrt(len(vals))))
    p = float(2.0 * stats.t.sf(abs(t), df=len(vals) - 1))
    return t, p


def _summarize_ext(res, group: str, width_pts: Optional[int], is_0dte_expiry_only: bool) -> dict:
    tr = res.trades
    m = res.metrics
    n = len(tr)
    if n == 0:
        return {"strategy_name": res.strategy_name, "group": group, "n_trades": 0}
    n_legs = int(tr["n_legs"].iloc[0])
    # For expiry-settled 0DTE verticals/ICs, fees paid at entry only; for calendars/30d, entry+exit legs (2*n_legs).
    # For 1DTE/back calendars, front expires (entry fee only) and back closes in market (2*fee) -> 3*fee total.
    if is_0dte_expiry_only:
        fee_mult = n_legs
    elif "1d_" in res.strategy_name:
        fee_mult = 3  # front open + back open + back close
    else:
        fee_mult = 2 * n_legs
    fee_per_tr = fee_mult * FEE_PER_LEG
    mid = tr["pnl_mid_gross"]
    drag = tr["execution_drag"]
    net = tr["pnl_exec_net"]
    pnl_50_fee = mid - 0.50 * drag - fee_per_tr
    pnl_100_fee = net - fee_per_tr
    t_mid, p_mid = _tstat(mid)
    t_50, p_50 = _tstat(pnl_50_fee)
    t_net, _ = _tstat(net)
    drag_sum = float(drag.sum())
    mid_sum = float(mid.sum())
    be_alpha = (mid_sum - n * fee_per_tr) / drag_sum if drag_sum > 0 else np.nan
    is_tr = tr[tr["entry_date"].dt.year <= 2022]
    oos_tr = tr[tr["entry_date"].dt.year >= 2023]
    is_50 = float((is_tr["pnl_mid_gross"] - 0.50 * is_tr["execution_drag"] - fee_per_tr).sum()) if len(is_tr) else 0.0
    oos_50 = float((oos_tr["pnl_mid_gross"] - 0.50 * oos_tr["execution_drag"] - fee_per_tr).sum()) if len(oos_tr) else 0.0
    return {
        "strategy_name": res.strategy_name,
        "group": group,
        "settlement": m["settlement"],
        "width_pts": width_pts,
        "n_trades": n,
        "mean_dte_front": round(float(tr["entry_dte_front"].mean()), 1),
        "mean_dte_back": round(float(tr["entry_dte_back"].mean()), 1),
        "avg_hold_td": m["avg_holding_td"],
        "avg_cap_req": round(float(tr["capital_required"].mean()), 1),
        "win_rate_mid_pct": round(100.0 * float((mid > 0).mean()), 1),
        "win_rate_net_pct": m["win_rate_pct"],
        "pnl_mid_sum": round(mid_sum, 2),
        "exec_drag_sum": round(drag_sum, 2),
        "avg_exec_drag": round(float(drag.mean()), 2),
        "pnl_50_fee1_sum": round(float(pnl_50_fee.sum()), 2),
        "pnl_net_sum": round(float(net.sum()), 2),
        "pnl_net_fee1_sum": round(float(pnl_100_fee.sum()), 2),
        "avg_roc_net_pct": m["avg_roc_net_pct"],
        "sharpe_liq": m["sharpe_liq"],
        "sharpe_mid": m["sharpe_mid"],
        "max_dd_usd": m["max_drawdown_usd"],
        "t_mid": round(t_mid, 2),
        "p_mid": round(p_mid, 4),
        "t_50_fee1": round(t_50, 2),
        "t_net": round(t_net, 2),
        "breakeven_alpha_fee1": round(float(be_alpha), 3) if np.isfinite(be_alpha) else None,
        "is_20_22_mid": round(float(is_tr["pnl_mid_gross"].sum()), 2) if len(is_tr) else 0.0,
        "oos_23_24_mid": round(float(oos_tr["pnl_mid_gross"].sum()), 2) if len(oos_tr) else 0.0,
        "is_20_22_50_fee1": round(is_50, 2),
        "oos_23_24_50_fee1": round(oos_50, 2),
        "exit_reasons": m["exit_reasons"],
        "skipped_reasons": m["skipped_reasons"],
        "accounting_passed": res.accounting_check["passed"],
    }


def main() -> None:
    t0 = time.time()
    daily_feat = load_daily_features().sort_values("date").reset_index(drop=True)
    spot_daily = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    trading_dates = [pd.Timestamp(d) for d in spot_daily["date"]]
    next_td_map = dict(zip(trading_dates[:-1], trading_dates[1:]))
    final_dt = trading_dates[-1]

    engine = BacktestEngine(daily_feat, spot_daily)

    sel_0dte = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4,
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )
    sel_0dte_p = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4, cp_flag="P",
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )
    sel_0dte_c = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4, cp_flag="C",
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )
    sel_30d = ContractSelectionRules(
        target_dte=30, min_dte=21, max_dte=45, max_rel_spread=1.0,
    )
    entry_daily = EntryRules(frequency="daily", max_concurrent_positions=1)
    entry_weekly = EntryRules(frequency="weekly", max_concurrent_positions=1)
    entry_biweekly = EntryRules(frequency="biweekly", max_concurrent_positions=1)
    entry_monthly = EntryRules(frequency="monthly", max_concurrent_positions=1)
    exit_exp = ExitRules(min_dte=None)
    exit_30d_ic = ExitRules(
        profit_target_pct=0.50, profit_target_basis="credit",
        stop_loss_pct=2.00, stop_loss_basis="credit", min_dte=7,
    )
    exit_cal_ptsl = ExitRules(
        profit_target_pct=0.35, profit_target_basis="debit",
        stop_loss_pct=0.40, stop_loss_basis="debit", min_dte=3,
        close_back_on_front_expiry=True,
    )
    exit_cal_hold = ExitRules(min_dte=3, close_back_on_front_expiry=True)
    exit_cal_front_exp = ExitRules(min_dte=None, close_back_on_front_expiry=True)
    sizing_1 = SizingRules(mode="fixed_contracts", fixed_contracts=1)

    # ---------- PM_NDXP PASS ----------
    pm_specs: list[tuple[OptionStrategy, str, Optional[int], bool]] = []
    # Wide 0DTE ICs + BPC/BCC controls ($400, $500)
    for w in (400, 500):
        pm_specs.append((NextDayIronCondor(next_td_map=next_td_map, am_settlement=0, short_put_delta=0.20, short_call_delta=0.20, wing_width_pts=float(w), name=f"ic_20d_w{w}_PM_NDXP", entry=entry_daily, selection=sel_0dte, exit=exit_exp, sizing=sizing_1), "0dte_ic_20d", w, True))
        pm_specs.append((NextDayIronCondor(next_td_map=next_td_map, am_settlement=0, short_put_delta=0.20, short_call_delta=0.10, wing_width_pts=float(w), name=f"ic_20p10c_w{w}_PM_NDXP", entry=entry_daily, selection=sel_0dte, exit=exit_exp, sizing=sizing_1), "0dte_ic_20p10c", w, True))
        pm_specs.append((NextDayVerticalSpread(next_td_map=next_td_map, am_settlement=0, variant="bull_put_credit", short_delta=0.20, wing_width_pts=float(w), name=f"bpc_20d_w{w}_PM_NDXP", entry=entry_daily, selection=sel_0dte_p, exit=exit_exp, sizing=sizing_1), "0dte_bpc_20d", w, True))
        pm_specs.append((NextDayVerticalSpread(next_td_map=next_td_map, am_settlement=0, variant="bear_call_credit", short_delta=0.20, wing_width_pts=float(w), name=f"bcc_20d_w{w}_PM_NDXP", entry=entry_daily, selection=sel_0dte_c, exit=exit_exp, sizing=sizing_1), "0dte_bcc_20d", w, True))
        # Monthly 30DTE ICs ($400, $500)
        pm_specs.append((IronCondorStrategy(am_settlement=0, short_put_delta=0.20, short_call_delta=0.20, wing_width_pts=float(w), name=f"ic30d_20d_w{w}_PM_NDXP", entry=entry_monthly, selection=sel_30d, exit=exit_30d_ic, sizing=sizing_1), "30d_ic_20d", w, False))

    # PM Long Call Calendars
    pm_specs.extend([
        (FlexibleCallCalendar(0, "cal_1d_7d_atm_PM_NDXP", 1, 4, 1, 6, 12, 7, min_dte_gap=4, next_td_map=next_td_map, entry=entry_daily, exit=exit_cal_front_exp, max_rel_spread=None), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_1d_30d_atm_PM_NDXP", 1, 4, 1, 25, 38, 30, min_dte_gap=20, next_td_map=next_td_map, entry=entry_daily, exit=exit_cal_front_exp, max_rel_spread=None), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_7d_30d_atm_PM_NDXP", 5, 10, 7, 25, 40, 30, min_dte_gap=18, entry=entry_weekly, exit=ExitRules(min_dte=1, close_back_on_front_expiry=True), max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_14d_45d_atm_PM_NDXP", 11, 18, 14, 38, 55, 45, min_dte_gap=22, entry=entry_biweekly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_30_60_atm_ptsl_PM_NDXP", 20, 40, 30, 50, 85, 60, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_ptsl, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_30_60_atm_hold_PM_NDXP", 20, 40, 30, 50, 85, 60, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_30_60_otm2pct_hold_PM_NDXP", 20, 40, 30, 50, 85, 60, min_dte_gap=20, otm_pct=0.02, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_30_90_atm_hold_PM_NDXP", 20, 40, 30, 75, 115, 90, min_dte_gap=45, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(0, "cal_60_90_atm_hold_PM_NDXP", 48, 72, 60, 78, 115, 90, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
    ])

    # ---------- AM_NDX PASS ----------
    am_specs: list[tuple[OptionStrategy, str, Optional[int], bool]] = []
    for w in (400, 500):
        am_specs.append((NextDayMoneynessCondorAM(next_td_map=next_td_map, width_pts=float(w), otm_pct=0.01), "am_0dte_otm1pct_ic", w, True))
        am_specs.append((IronCondorStrategy(am_settlement=1, short_put_delta=0.20, short_call_delta=0.20, wing_width_pts=float(w), name=f"ic30d_20d_w{w}_AM_NDX", entry=entry_monthly, selection=sel_30d, exit=exit_30d_ic, sizing=sizing_1), "30d_ic_20d", w, False))

    am_specs.extend([
        (FlexibleCallCalendar(1, "cal_30_60_atm_ptsl_AM_NDX", 20, 42, 30, 50, 90, 60, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_ptsl, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(1, "cal_30_60_atm_hold_AM_NDX", 20, 42, 30, 50, 90, 60, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(1, "cal_30_60_otm2pct_hold_AM_NDX", 20, 42, 30, 50, 90, 60, min_dte_gap=20, otm_pct=0.02, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(1, "cal_30_90_atm_hold_AM_NDX", 20, 42, 30, 75, 115, 90, min_dte_gap=45, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
        (FlexibleCallCalendar(1, "cal_60_90_atm_hold_AM_NDX", 45, 72, 60, 75, 115, 90, min_dte_gap=20, entry=entry_monthly, exit=exit_cal_hold, max_rel_spread=1.0), "call_calendar", None, False),
    ])

    print(f"Running {len(pm_specs)} PM_NDXP strategies (dte <= 120)...")
    pm_res = engine.run_on_stream([s for s, _, _, _ in pm_specs], _iter_filtered_days(0, 120), final_date=final_dt)

    print(f"Running {len(am_specs)} AM_NDX strategies (dte <= 120)...")
    am_res = engine.run_on_stream([s for s, _, _, _ in am_specs], _iter_filtered_days(1, 120), final_date=final_dt)

    all_meta = pm_specs + am_specs
    all_res = {**pm_res, **am_res}

    summary_rows = []
    width_ext_rows = []
    trades_parts = []
    eq_parts = []
    for s, grp, w, is_0d_exp in all_meta:
        r = all_res[s.name]
        assert r.accounting_check["passed"], f"Accounting failed: {s.name} -> {r.accounting_check}"
        summary_rows.append(_summarize_ext(r, grp, w, is_0d_exp))
        if grp in {"0dte_ic_20d", "0dte_bpc_20d", "0dte_bcc_20d", "am_0dte_otm1pct_ic"} and w is not None:
            fam_map = {
                "0dte_ic_20d": "iron_condor_20d",
                "0dte_bpc_20d": "bull_put_credit_20d",
                "0dte_bcc_20d": "bear_call_credit_20d",
                "am_0dte_otm1pct_ic": "am_otm1pct_condor",
            }
            width_ext_rows.append(_summarize_width_run(r, fam_map[grp], w))
        if not r.trades.empty:
            tdf = r.trades.copy()
            tdf["group"] = grp
            tdf["width_pts"] = w if w is not None else np.nan
            trades_parts.append(tdf)
        ec = r.equity_curve.copy()
        ec["strategy_name"] = s.name
        ec["group"] = grp
        ec["settlement"] = r.spec.settlement
        eq_parts.append(ec)

    sum_df = pd.DataFrame(summary_rows)
    trades_df = pd.concat(trades_parts, ignore_index=True)
    eq_df = pd.concat(eq_parts, ignore_index=True)

    # Combine $10-$300 from Phase 10b with new $400-$500 width metrics!
    p10b_df = pd.read_csv(RESULTS_TABLES / "phase10_0dte_width_metrics.csv")
    full_width_df = pd.concat([p10b_df, pd.DataFrame(width_ext_rows)], ignore_index=True)
    full_width_df = full_width_df.sort_values(["settlement", "family", "target_width_pts"]).reset_index(drop=True)

    # Term-structure & regime conditioning on call calendars
    cal_tr = trades_df[trades_df["group"] == "call_calendar"].copy()
    feat_cols = ["date", "vol_regime_trailing", "iv_term_slope_91_30", "iv_30d_pct_rank_252d"]
    cal_tr = cal_tr.merge(daily_feat[feat_cols], left_on="entry_date", right_on="date", how="left", suffixes=("", "_f"))
    cal_tr["term_state"] = np.where(cal_tr["iv_term_slope_91_30"] >= 0, "contango", "backwardation")
    cal_cond_rows = []
    for sname, g_all in cal_tr.groupby("strategy_name"):
        fee_mult = 3 if "1d_" in sname else 4
        for dim, col in [("term_structure", "term_state"), ("regime", "vol_regime_trailing")]:
            for bkt, g in g_all.groupby(col):
                if len(g) < 8:
                    continue
                pnl50 = g["pnl_mid_gross"] - 0.50 * g["execution_drag"] - fee_mult * FEE_PER_LEG
                t_m, _ = _tstat(g["pnl_mid_gross"])
                t_50, _ = _tstat(pnl50)
                cal_cond_rows.append({
                    "strategy_name": sname,
                    "dimension": dim,
                    "bucket": str(bkt),
                    "n": int(len(g)),
                    "avg_mid": round(float(g["pnl_mid_gross"].mean()), 1),
                    "avg_50_fee1": round(float(pnl50.mean()), 1),
                    "avg_net": round(float(g["pnl_exec_net"].mean()), 1),
                    "sum_mid": round(float(g["pnl_mid_gross"].sum()), 1),
                    "sum_50_fee1": round(float(pnl50.sum()), 1),
                    "t_mid": round(t_m, 2),
                    "t_50_fee1": round(t_50, 2),
                    "win_mid_pct": round(100.0 * float((g["pnl_mid_gross"] > 0).mean()), 1),
                })
    cal_cond_df = pd.DataFrame(cal_cond_rows)

    # Save outputs
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    sum_df.to_csv(RESULTS_TABLES / "phase11b_metrics.csv", index=False)
    full_width_df.to_csv(RESULTS_TABLES / "phase11b_0dte_widths_10_to_500.csv", index=False)
    cal_cond_df.to_csv(RESULTS_TABLES / "phase11b_calendar_conditioning.csv", index=False)
    trades_df.to_parquet(RESULTS_TABLES / "phase11b_trades.parquet", index=False)
    eq_df.to_parquet(RESULTS_TABLES / "phase11b_equity.parquet", index=False)

    elapsed = time.time() - t0
    meta = {
        "elapsed_seconds": round(elapsed, 2),
        "n_runs": len(all_meta),
        "all_accounting_passed": True,
        "metrics": summary_rows,
    }
    (RESULTS_TABLES / "phase11b_summary.json").write_text(json.dumps(meta, indent=2))

    print(f"\nCompleted {len(all_meta)} Phase 11b runs in {elapsed:.1f}s (ALL accounting checks PASSED)")
    cols = [
        "strategy_name", "settlement", "n_trades", "mean_dte_front", "mean_dte_back",
        "avg_cap_req", "win_rate_mid_pct", "pnl_mid_sum", "exec_drag_sum",
        "pnl_50_fee1_sum", "pnl_net_sum", "t_mid", "t_50_fee1", "breakeven_alpha_fee1",
        "is_20_22_50_fee1", "oos_23_24_50_fee1",
    ]
    print("\n=== LONG CALL CALENDARS (ALL) ===")
    print(sum_df[sum_df["group"] == "call_calendar"][cols].sort_values("pnl_50_fee1_sum", ascending=False).to_string(index=False))
    print("\n=== $400 & $500 IRON CONDORS + 0DTE CONTROLS ===")
    print(sum_df[sum_df["group"] != "call_calendar"][cols].to_string(index=False))
    print("\n=== CALENDAR CONDITIONING: TERM STRUCTURE (contango vs backwardation) ===")
    print(cal_cond_df[cal_cond_df["dimension"] == "term_structure"].sort_values(["strategy_name", "bucket"]).to_string(index=False))


if __name__ == "__main__":
    main()
