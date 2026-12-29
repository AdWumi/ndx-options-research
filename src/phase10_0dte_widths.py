"""0DTE-style (next-trading-day 1DTE -> 0DTE) options spread width sweep.

Methodological note (zero lookahead):
- WRDS OptionMetrics provides END-OF-DAY quotes. On `dte == 0`, quotes sit at
  the closing bell near terminal intrinsic value (`impl_volatility` and `delta`
  are 100% null across all 712,462 0DTE rows), so entering at `dte == 0` EOD
  would introduce severe post-expiry / lookahead distortion.
- Therefore, we construct an honest, zero-lookahead 1-session 0DTE proxy:
  * Primary (`PM_NDXP`, `am_settlement=0`): enter at `t-1` EOD close for the
    contract expiring on the very next trading day (`exdate == next_td[t-1]`,
    covering 940 trading-day entries across 2020-2024; `dte=1` Tue-Fri,
    `dte=3` Fri->Mon, `dte=2/4` holidays), hold through the entire 0DTE
    trading session, and cash-settle at `spot_close` on `exdate`.
  * Secondary benchmark (`AM_NDX`, `am_settlement=1`, strictly separate):
    enter at Thursday close (`dte=1`) on the 60 monthly 3rd-Friday expiries
    using fixed ±1.0% moneyness short strikes (since AM `dte=1` has 0% IV/delta)
    and settle Friday morning at `spot_open` (SOQ proxy, overnight gap only).
"""

from __future__ import annotations

import json
import time
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.backtest import (
    BacktestEngine,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    IronCondorStrategy,
    OptionStrategy,
    SizingRules,
    VerticalSpreadStrategy,
)
from src.backtest.engine import REQUIRED_OPTION_COLUMNS
from src.backtest.strategies import (
    SelectedLegCandidate,
    TradeProposal,
    _build_proposal,
    _filter_tradable_quotes,
    _pick_strike_near,
    _reference_forward,
)
from src.data_loading import PROCESSED_FILES, RESULTS_TABLES, load_daily_features, load_processed

WIDTHS_PTS = (10, 25, 50, 100, 200, 300)
SHORT_DELTA = 0.20
INITIAL_CAPITAL = 1_000_000.0
FEE_STRESS_PER_CONTRACT = 1.00  # realistic NDX index exchange+broker fee stress reference


class NextDayVerticalSpread(VerticalSpreadStrategy):
    """VerticalSpreadStrategy restricted strictly to exdate == next_trading_day."""

    def __init__(self, next_td_map: dict[pd.Timestamp, pd.Timestamp], **kwargs) -> None:
        super().__init__(**kwargs)
        self._next_td_map = next_td_map

    def select_trade(
        self, date: pd.Timestamp, chain_df: pd.DataFrame, daily_row: pd.Series
    ) -> tuple[Optional[TradeProposal], str]:
        nxt = self._next_td_map.get(date)
        if nxt is None:
            return None, "no_next_trading_day"
        sub = chain_df[chain_df["exdate"] == nxt]
        if sub.empty:
            return None, "no_next_day_expiry"
        return super().select_trade(date, sub, daily_row)


class NextDayIronCondor(IronCondorStrategy):
    """IronCondorStrategy restricted strictly to exdate == next_trading_day."""

    def __init__(self, next_td_map: dict[pd.Timestamp, pd.Timestamp], **kwargs) -> None:
        super().__init__(**kwargs)
        self._next_td_map = next_td_map

    def select_trade(
        self, date: pd.Timestamp, chain_df: pd.DataFrame, daily_row: pd.Series
    ) -> tuple[Optional[TradeProposal], str]:
        nxt = self._next_td_map.get(date)
        if nxt is None:
            return None, "no_next_trading_day"
        sub = chain_df[chain_df["exdate"] == nxt]
        if sub.empty:
            return None, "no_next_day_expiry"
        return super().select_trade(date, sub, daily_row)


class NextDayMoneynessCondorAM(OptionStrategy):
    """AM_NDX overnight-gap-only condor (±otm_pct short strikes; no IV/delta needed at dte=1)."""

    def __init__(
        self,
        next_td_map: dict[pd.Timestamp, pd.Timestamp],
        width_pts: float,
        otm_pct: float = 0.01,
        initial_capital: float = INITIAL_CAPITAL,
        fee_per_contract: float = 0.0,
    ) -> None:
        from src.backtest.models import CapitalRules, StrategySpec

        self._next_td_map = next_td_map
        self.width_pts = float(width_pts)
        self.otm_pct = float(otm_pct)
        spec = StrategySpec(
            name=f"am_otm1pct_ic_w{int(width_pts)}_AM_NDX",
            strategy_type="am_overnight_iron_condor",
            am_settlement=1,
            description=f"AM overnight-gap-only ±{otm_pct:.1%} OTM condor, {int(width_pts)}pt wings.",
            entry=EntryRules(frequency="daily", max_concurrent_positions=1),
            selection=ContractSelectionRules(
                target_dte=1,
                min_dte=1,
                max_dte=4,
                require_positive_bid=True,
                require_valid_spread=True,
                require_non_null_iv=False,
                max_rel_spread=None,
            ),
            exit=ExitRules(min_dte=None),
            sizing=SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
                capital_formula="(max(put_width, call_width) - credit) * 100 * qty",
                expiration_rule="Settles Friday morning at spot_open SOQ proxy (overnight gap only)",
            ),
            extra_params={"width_pts": width_pts, "otm_pct": otm_pct},
        )
        super().__init__(spec)

    def select_trade(
        self, date: pd.Timestamp, chain_df: pd.DataFrame, daily_row: pd.Series
    ) -> tuple[Optional[TradeProposal], str]:
        nxt = self._next_td_map.get(date)
        if nxt is None:
            return None, "no_next_trading_day"
        slc = _filter_tradable_quotes(chain_df[chain_df["exdate"] == nxt], self.spec.selection)
        if slc.empty:
            return None, "no_next_day_expiry"
        fwd = _reference_forward(slc, daily_row)
        sp = _pick_strike_near(slc, "P", fwd * (1.0 - self.otm_pct), max_strike=fwd)
        sc = _pick_strike_near(slc, "C", fwd * (1.0 + self.otm_pct), min_strike=fwd)
        if sp is None or sc is None:
            return None, "missing_short_wings"
        lp = _pick_strike_near(slc, "P", float(sp["strike"]) - self.width_pts, max_strike=float(sp["strike"]))
        lc = _pick_strike_near(slc, "C", float(sc["strike"]) + self.width_pts, min_strike=float(sc["strike"]))
        if lp is None or lc is None:
            return None, "missing_long_wings"
        if not (float(lp["strike"]) < float(sp["strike"]) < float(sc["strike"]) < float(lc["strike"])):
            return None, "invalid_condor_strike_order"
        net_credit = float(sp["best_bid"] + sc["best_bid"] - lp["best_offer"] - lc["best_offer"])
        if net_credit <= 0.0:
            return None, "non_positive_credit"
        mult = int(sp["contract_size"])
        pw = (float(sp["strike"]) - float(lp["strike"])) * mult
        cw = (float(lc["strike"]) - float(sc["strike"])) * mult
        max_w = max(pw, cw)
        cred_d = net_credit * mult
        if cred_d >= max_w:
            return None, "inverted_credit_ge_width"
        legs = [
            SelectedLegCandidate(lp, +1, "long_put"),
            SelectedLegCandidate(sp, -1, "short_put"),
            SelectedLegCandidate(sc, -1, "short_call"),
            SelectedLegCandidate(lc, +1, "long_call"),
        ]
        return _build_proposal(legs, max_w - cred_d, max_w, max_w - cred_d, cred_d), "ok"


def _load_short_dte_stream(am_settlement: int, trading_dates: list[pd.Timestamp]):
    """Load all dte <= 4 rows for one settlement type once and yield every trading day."""
    dset = ds.dataset(PROCESSED_FILES["ndx_options_research"], format="parquet")
    use_cols = [c for c in REQUIRED_OPTION_COLUMNS if c in set(dset.schema.names)]
    flt = (ds.field("am_settlement") == int(am_settlement)) & (ds.field("dte") <= 4)
    df = dset.to_table(columns=use_cols, filter=flt).to_pandas()
    grouped = {pd.Timestamp(dt): g for dt, g in df.groupby("date", sort=True)}
    empty = df.iloc[0:0]
    for dt in trading_dates:
        yield dt, grouped.get(dt, empty)


def _summarize_width_run(res, family: str, target_width: int, fee_stress: float = FEE_STRESS_PER_CONTRACT) -> dict:
    m = res.metrics
    tr = res.trades
    lg = res.legs
    n_trades = len(tr)
    if n_trades > 0:
        # Compute realized wing width from legs
        widths = []
        for pid, g in lg.groupby("position_id"):
            puts = g[g["cp_flag"] == "P"]["strike"].to_numpy()
            calls = g[g["cp_flag"] == "C"]["strike"].to_numpy()
            w_list = []
            if len(puts) == 2:
                w_list.append(abs(puts[1] - puts[0]))
            if len(calls) == 2:
                w_list.append(abs(calls[1] - calls[0]))
            widths.append(max(w_list) if w_list else np.nan)
        mean_realized_width = float(np.nanmean(widths))
        avg_credit = float((-tr["entry_net_exec_per_unit"] * 100.0).mean())
        avg_credit_mid = float((-tr["entry_net_mid_per_unit"] * 100.0).mean())
        avg_cap = float(tr["capital_required"].mean())
        n_legs = int(tr["n_legs"].iloc[0])
        # Entry-only commissions (cash-settled expiry carries $0 exercise fee in base model)
        fee_stress_total = n_trades * n_legs * fee_stress
        pnl_net_fee1 = float(tr["pnl_exec_net"].sum()) - fee_stress_total
        # Drag as % of avg collateral width & % of credit mid
        avg_drag = float(tr["execution_drag"].mean())
        drag_pct_width = 100.0 * avg_drag / max(mean_realized_width * 100.0, 1e-9)
        drag_pct_mid_credit = 100.0 * avg_drag / max(avg_credit_mid, 1e-9)
        # Daily ROC stats & max loss hits (pnl <= -0.95 * capital_required)
        full_loss_rate = 100.0 * float((tr["roc_net"] <= -0.95).mean())
        breach_rate = 100.0 * float((tr["pnl_exec_net"] < 0).mean())
        # Annualized Sharpe on trade-level ROC stream? Better: portfolio equity Sharpe (already in m)
        # Also compute PnL per $1,000 of width & Calmar
        total_pnl_net = float(tr["pnl_exec_net"].sum())
        total_pnl_mid = float(tr["pnl_mid_gross"].sum())
        pnl_per_trade_per_1k_width = total_pnl_net / (n_trades * max(mean_realized_width / 10.0, 1e-9))
        # Return on average capital deployed over 5 yrs
        cum_roac_pct = 100.0 * total_pnl_net / max(avg_cap, 1e-9)
        cum_roac_mid_pct = 100.0 * total_pnl_mid / max(avg_cap, 1e-9)
        # Separate 2020-2022 vs 2023-2024 sub-periods (daily PM expansion!)
        pnl_20_22 = float(tr[tr["entry_date"].dt.year <= 2022]["pnl_exec_net"].sum())
        pnl_23_24 = float(tr[tr["entry_date"].dt.year >= 2023]["pnl_exec_net"].sum())
    else:
        mean_realized_width = avg_credit = avg_credit_mid = avg_cap = 0.0
        fee_stress_total = pnl_net_fee1 = drag_pct_width = drag_pct_mid_credit = 0.0
        full_loss_rate = breach_rate = pnl_per_trade_per_1k_width = 0.0
        cum_roac_pct = cum_roac_mid_pct = pnl_20_22 = pnl_23_24 = 0.0
        n_legs = 0

    sk = res.skipped_signals
    skip_nonpos = int((sk["reason"] == "non_positive_credit").sum()) if not sk.empty else 0
    skip_missing = int(sk["reason"].isin(["missing_long_wings", "missing_short_wings", "missing_short_leg", "missing_paired_leg", "degenerate_strikes", "invalid_condor_strike_order"]).sum()) if not sk.empty else 0

    return {
        "strategy_name": res.strategy_name,
        "family": family,
        "settlement": m["settlement"],
        "target_width_pts": target_width,
        "mean_realized_width_pts": round(mean_realized_width, 1),
        "n_trades": n_trades,
        "skip_non_positive_credit": skip_nonpos,
        "skip_missing_leg": skip_missing,
        "avg_credit_exec": round(avg_credit, 2),
        "avg_credit_mid": round(avg_credit_mid, 2),
        "avg_capital_req": round(avg_cap, 2),
        "avg_exec_drag": round(float(m["avg_execution_drag"]), 2),
        "drag_pct_of_width": round(drag_pct_width, 2),
        "drag_pct_of_mid_credit": round(drag_pct_mid_credit, 2),
        "win_rate_pct": m["win_rate_pct"],
        "loss_rate_pct": round(breach_rate, 2),
        "near_max_loss_pct": round(full_loss_rate, 2),
        "profit_factor": m["profit_factor"],
        "total_pnl_mid_gross": m["total_pnl_mid_gross"],
        "total_exec_drag": m["total_execution_drag"],
        "total_pnl_exec_net": m["total_pnl_exec_net"],
        "total_pnl_net_fee1": round(pnl_net_fee1, 2),
        "cum_roac_mid_pct": round(cum_roac_mid_pct, 2),
        "cum_roac_net_pct": round(cum_roac_pct, 2),
        "avg_roc_per_trade_pct": m["avg_roc_net_pct"],
        "sharpe_liq": m["sharpe_liq"],
        "sharpe_mid": m["sharpe_mid"],
        "max_drawdown_usd": m["max_drawdown_usd"],
        "pnl_2020_2022": round(pnl_20_22, 2),
        "pnl_2023_2024": round(pnl_23_24, 2),
        "pnl_per_1k_width_per_trade": round(pnl_per_trade_per_1k_width, 2),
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

    # 1) Primary sweep: PM_NDXP 1DTE -> 0DTE full trading session (940 eligible entry days)
    pm_strategies: list[tuple[OptionStrategy, str, int]] = []
    sel_pm = ContractSelectionRules(
        target_dte=1,
        min_dte=1,
        max_dte=4,
        require_positive_bid=True,
        require_valid_spread=True,
        require_non_null_iv=True,
        max_rel_spread=None,  # keep real quotes; explicitly measure drag & skips
    )
    entry_daily = EntryRules(frequency="daily", max_concurrent_positions=1)
    exit_exp = ExitRules(min_dte=None)  # hold to cash settlement at 0DTE close
    sizing_1 = SizingRules(mode="fixed_contracts", fixed_contracts=1)

    for w in WIDTHS_PTS:
        pm_strategies.append((
            NextDayIronCondor(
                next_td_map=next_td_map,
                am_settlement=0,
                short_put_delta=SHORT_DELTA,
                short_call_delta=SHORT_DELTA,
                wing_width_pts=float(w),
                name=f"ic_20d_w{w}_PM_NDXP",
                entry=entry_daily,
                selection=sel_pm,
                exit=exit_exp,
                sizing=sizing_1,
                initial_capital=INITIAL_CAPITAL,
            ),
            "iron_condor_20d",
            w,
        ))
        pm_strategies.append((
            NextDayVerticalSpread(
                next_td_map=next_td_map,
                am_settlement=0,
                variant="bull_put_credit",
                short_delta=SHORT_DELTA,
                wing_width_pts=float(w),
                name=f"bpc_20d_w{w}_PM_NDXP",
                entry=entry_daily,
                selection=ContractSelectionRules(
                    target_dte=1, min_dte=1, max_dte=4, cp_flag="P",
                    require_positive_bid=True, require_valid_spread=True,
                    require_non_null_iv=True, max_rel_spread=None,
                ),
                exit=exit_exp,
                sizing=sizing_1,
                initial_capital=INITIAL_CAPITAL,
            ),
            "bull_put_credit_20d",
            w,
        ))
        pm_strategies.append((
            NextDayVerticalSpread(
                next_td_map=next_td_map,
                am_settlement=0,
                variant="bear_call_credit",
                short_delta=SHORT_DELTA,
                wing_width_pts=float(w),
                name=f"bcc_20d_w{w}_PM_NDXP",
                entry=entry_daily,
                selection=ContractSelectionRules(
                    target_dte=1, min_dte=1, max_dte=4, cp_flag="C",
                    require_positive_bid=True, require_valid_spread=True,
                    require_non_null_iv=True, max_rel_spread=None,
                ),
                exit=exit_exp,
                sizing=sizing_1,
                initial_capital=INITIAL_CAPITAL,
            ),
            "bear_call_credit_20d",
            w,
        ))

    pm_res = engine.run_on_stream(
        [s for s, _, _ in pm_strategies],
        _load_short_dte_stream(0, trading_dates),
        final_date=final_dt,
    )

    # 2) Secondary benchmark: AM_NDX overnight-gap-only (60 monthly events, ±1.0% OTM)
    am_strategies: list[tuple[OptionStrategy, str, int]] = [
        (NextDayMoneynessCondorAM(next_td_map=next_td_map, width_pts=float(w), otm_pct=0.01), "am_otm1pct_condor", w)
        for w in WIDTHS_PTS
    ]
    am_res = engine.run_on_stream(
        [s for s, _, _ in am_strategies],
        _load_short_dte_stream(1, trading_dates),
        final_date=final_dt,
    )

    all_meta = pm_strategies + am_strategies
    all_res = {**pm_res, **am_res}

    rows = []
    trades_parts = []
    eq_parts = []
    for s, fam, w in all_meta:
        r = all_res[s.name]
        assert r.accounting_check["passed"], f"Accounting failed for {s.name}: {r.accounting_check}"
        row = _summarize_width_run(r, fam, w)
        rows.append(row)
        if not r.trades.empty:
            tdf = r.trades.copy()
            tdf["family"] = fam
            tdf["target_width_pts"] = w
            trades_parts.append(tdf)
        ec = r.equity_curve.copy()
        ec["strategy_name"] = s.name
        ec["family"] = fam
        ec["target_width_pts"] = w
        ec["settlement"] = r.spec.settlement
        eq_parts.append(ec)

    summary_df = pd.DataFrame(rows)
    trades_all = pd.concat(trades_parts, ignore_index=True)
    eq_all = pd.concat(eq_parts, ignore_index=True)

    # Yearly breakdown for PM Iron Condor across widths
    pm_ic_trades = trades_all[trades_all["family"] == "iron_condor_20d"].copy()
    pm_ic_trades["year"] = pm_ic_trades["entry_date"].dt.year
    yearly_ic = (
        pm_ic_trades.groupby(["target_width_pts", "year"])
        .agg(
            n_trades=("pnl_exec_net", "size"),
            win_rate_pct=("pnl_exec_net", lambda x: round(100.0 * (x > 0).mean(), 1)),
            pnl_mid_gross=("pnl_mid_gross", "sum"),
            exec_drag=("execution_drag", "sum"),
            pnl_exec_net=("pnl_exec_net", "sum"),
            avg_roc_pct=("roc_net", lambda x: round(100.0 * x.mean(), 2)),
        )
        .reset_index()
    )

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_TABLES / "phase10_0dte_width_metrics.csv", index=False)
    yearly_ic.to_csv(RESULTS_TABLES / "phase10_0dte_ic_by_year.csv", index=False)
    trades_all.to_parquet(RESULTS_TABLES / "phase10_0dte_trades.parquet", index=False)
    eq_all.to_parquet(RESULTS_TABLES / "phase10_0dte_equity.parquet", index=False)

    elapsed = time.time() - t0
    meta = {
        "elapsed_seconds": round(elapsed, 2),
        "n_runs": len(all_meta),
        "all_accounting_passed": True,
        "widths_pts": list(WIDTHS_PTS),
        "short_delta_pm": SHORT_DELTA,
        "otm_pct_am": 0.01,
        "fee_stress_per_contract": FEE_STRESS_PER_CONTRACT,
        "pm_summary": summary_df[summary_df["settlement"] == "PM_NDXP"].to_dict(orient="records"),
        "am_summary": summary_df[summary_df["settlement"] == "AM_NDX"].to_dict(orient="records"),
    }
    (RESULTS_TABLES / "phase10_0dte_summary.json").write_text(json.dumps(meta, indent=2))

    print(f"Completed {len(all_meta)} 0DTE-style width backtests in {elapsed:.1f}s (ALL accounting checks PASSED)")
    cols = [
        "family", "target_width_pts", "mean_realized_width_pts", "n_trades",
        "skip_non_positive_credit", "avg_credit_mid", "avg_exec_drag",
        "drag_pct_of_width", "win_rate_pct", "total_pnl_mid_gross",
        "total_pnl_exec_net", "total_pnl_net_fee1", "avg_roc_per_trade_pct", "sharpe_liq", "max_drawdown_usd",
    ]
    print("\n=== PM_NDXP (1DTE -> 0DTE Full Trading Session) ===")
    print(summary_df[summary_df["settlement"] == "PM_NDXP"][cols].to_string(index=False))
    print("\n=== AM_NDX (Overnight-Gap-Only, 60 Monthly 3rd-Friday Events, ±1% OTM) ===")
    print(summary_df[summary_df["settlement"] == "AM_NDX"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
