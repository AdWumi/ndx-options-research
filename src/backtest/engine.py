"""Streaming, AM/PM-separated options backtesting engine with exact Reg-T accounting."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Iterator, Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.calculations import execution_price
from src.data_loading import PROCESSED_FILES
from src.backtest.models import (
    BacktestResult,
    OptionLeg,
    Position,
    SkippedSignal,
    settlement_label,
)
from src.backtest.strategies import OptionStrategy, TradeProposal

REQUIRED_OPTION_COLUMNS = [
    "date",
    "exdate",
    "optionid",
    "symbol",
    "cp_flag",
    "am_settlement",
    "contract_size",
    "dte",
    "strike",
    "best_bid",
    "best_offer",
    "mid",
    "spread",
    "rel_spread",
    "impl_volatility",
    "delta",
    "gamma",
    "vega",
    "theta",
    "volume",
    "open_interest",
    "spot_close",
    "forward_price_om",
    "r_interp",
    "flag_ask_le_bid",
    "flag_neg_bid_or_offer",
    "flag_zero_bid",
    "flag_missing_iv",
]


def _intrinsic_payoff(cp_flag: str, strike: float, spot: float) -> float:
    if cp_flag == "C":
        return max(spot - strike, 0.0)
    if cp_flag == "P":
        return max(strike - spot, 0.0)
    raise ValueError(f"Unknown cp_flag {cp_flag!r}")


def _compute_metrics(
    strategy_name: str,
    am_settlement: int,
    initial_capital: float,
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    skipped_df: pd.DataFrame,
) -> dict[str, object]:
    """Compute portfolio and trade-level performance & execution diagnostics."""
    n_days = len(equity_df)
    ann_factor = 252.0
    if n_days >= 2:
        eq = equity_df["equity_liq"].to_numpy(dtype=float)
        eq_mid = equity_df["equity_mid"].to_numpy(dtype=float)
        rets = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
        rets_mid = np.diff(eq_mid) / np.maximum(eq_mid[:-1], 1e-12)
        total_ret = eq[-1] / initial_capital - 1.0
        total_ret_mid = eq_mid[-1] / initial_capital - 1.0
        cagr = (eq[-1] / initial_capital) ** (ann_factor / max(n_days - 1, 1)) - 1.0
        vol = float(np.std(rets, ddof=1) * np.sqrt(ann_factor)) if len(rets) > 1 else 0.0
        mean_ret = float(np.mean(rets) * ann_factor)
        sharpe = mean_ret / vol if vol > 1e-12 else 0.0
        downside = rets[rets < 0]
        down_vol = float(np.sqrt(np.mean(downside**2) * ann_factor)) if len(downside) > 0 else 0.0
        sortino = mean_ret / down_vol if down_vol > 1e-12 else 0.0
        peak = np.maximum.accumulate(eq)
        dd_abs = eq - peak
        dd_pct = eq / np.maximum(peak, 1e-12) - 1.0
        max_dd_usd = float(dd_abs.min())
        max_dd_pct = float(dd_pct.min())
        sharpe_mid = (
            float(np.mean(rets_mid) * ann_factor) / (float(np.std(rets_mid, ddof=1) * np.sqrt(ann_factor)))
            if len(rets_mid) > 1 and np.std(rets_mid, ddof=1) > 1e-12
            else 0.0
        )
    else:
        total_ret = total_ret_mid = cagr = vol = sharpe = sortino = sharpe_mid = 0.0
        max_dd_usd = max_dd_pct = 0.0

    n_trades = len(trades_df)
    if n_trades > 0:
        pnl_net = trades_df["pnl_exec_net"]
        pnl_gross = trades_df["pnl_exec_gross"]
        pnl_mid = trades_df["pnl_mid_gross"]
        wins = pnl_net[pnl_net > 0]
        losses = pnl_net[pnl_net < 0]
        gross_profit = float(wins.sum()) if len(wins) else 0.0
        gross_loss = float(losses.sum()) if len(losses) else 0.0
        profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else float("inf")
        win_rate = float((pnl_net > 0).mean())
        avg_pnl_net = float(pnl_net.mean())
        avg_pnl_mid = float(pnl_mid.mean())
        avg_drag = float(trades_df["execution_drag"].mean())
        total_drag = float(trades_df["execution_drag"].sum())
        total_comm = float(trades_df["commissions"].sum())
        avg_roc = float(trades_df["roc_net"].mean())
        med_roc = float(trades_df["roc_net"].median())
        avg_hold = float(trades_df["holding_td"].mean())
        exit_counts = trades_df["exit_reason"].value_counts().to_dict()
        total_pnl_net = float(pnl_net.sum())
        total_pnl_gross = float(pnl_gross.sum())
        total_pnl_mid = float(pnl_mid.sum())
    else:
        profit_factor = win_rate = avg_pnl_net = avg_pnl_mid = avg_drag = 0.0
        total_drag = total_comm = avg_roc = med_roc = avg_hold = 0.0
        total_pnl_net = total_pnl_gross = total_pnl_mid = 0.0
        exit_counts = {}

    skip_counts = (
        skipped_df["reason"].value_counts().to_dict() if not skipped_df.empty else {}
    )
    avg_cap_util = (
        float((equity_df["capital_employed"] / initial_capital).mean())
        if n_days > 0
        else 0.0
    )

    return {
        "strategy_name": strategy_name,
        "settlement": settlement_label(am_settlement),
        "n_trading_days": int(n_days),
        "initial_capital": round(initial_capital, 2),
        "final_equity_liq": round(float(equity_df["equity_liq"].iloc[-1]), 2) if n_days else initial_capital,
        "final_equity_mid": round(float(equity_df["equity_mid"].iloc[-1]), 2) if n_days else initial_capital,
        "n_trades": int(n_trades),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else None,
        "total_pnl_exec_net": round(total_pnl_net, 2),
        "total_pnl_exec_gross": round(total_pnl_gross, 2),
        "total_pnl_mid_gross": round(total_pnl_mid, 2),
        "total_execution_drag": round(total_drag, 2),
        "total_commissions": round(total_comm, 2),
        "avg_pnl_net": round(avg_pnl_net, 2),
        "avg_pnl_mid": round(avg_pnl_mid, 2),
        "avg_execution_drag": round(avg_drag, 2),
        "avg_roc_net_pct": round(avg_roc * 100.0, 2),
        "median_roc_net_pct": round(med_roc * 100.0, 2),
        "total_return_liq_pct": round(total_ret * 100.0, 2),
        "total_return_mid_pct": round(total_ret_mid * 100.0, 2),
        "cagr_liq_pct": round(cagr * 100.0, 2),
        "ann_vol_liq_pct": round(vol * 100.0, 2),
        "sharpe_liq": round(sharpe, 3),
        "sharpe_mid": round(sharpe_mid, 3),
        "sortino_liq": round(sortino, 3),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_drawdown_pct": round(max_dd_pct * 100.0, 2),
        "avg_holding_td": round(avg_hold, 2),
        "avg_capital_util_pct": round(avg_cap_util * 100.0, 2),
        "exit_reasons": exit_counts,
        "skipped_reasons": skip_counts,
    }


class _StrategyBook:
    """Isolated cash, collateral, open positions, and ledgers for one strategy."""

    def __init__(self, strategy: OptionStrategy) -> None:
        self.strategy = strategy
        self.strategy.reset()
        self.initial_capital = float(strategy.spec.capital.initial_capital)
        self.cash = self.initial_capital
        self.collateral_locked = 0.0
        self.realized_pnl_net = 0.0
        self.open_positions: list[Position] = []
        self.closed_positions: list[Position] = []
        self.skipped: list[SkippedSignal] = []
        self.equity_rows: list[dict[str, object]] = []
        self._next_pos_id = 1
        self.max_cash_identity_err = 0.0
        self.max_liq_identity_err = 0.0

    @property
    def fee_per_contract(self) -> float:
        return float(self.strategy.spec.capital.fee_per_contract)

    def current_equity_mid(self) -> float:
        return self.cash + sum(p.current_mid_value() for p in self.open_positions)

    def current_equity_liq(self) -> float:
        return self.cash + sum(p.current_liq_value() for p in self.open_positions)

    def buying_power(self) -> float:
        return self.cash - self.collateral_locked

    def capital_employed(self) -> float:
        return sum(p.capital_required for p in self.open_positions)

    def _open_position(
        self,
        date: pd.Timestamp,
        proposal: TradeProposal,
        qty: int,
        daily_row: pd.Series,
    ) -> Position:
        legs: list[OptionLeg] = []
        entry_cf = 0.0
        entry_mid_val = 0.0
        entry_spread = 0.0
        tot_delta = tot_gamma = tot_vega = tot_theta = 0.0
        dtes: list[int] = []

        for cand in proposal.legs:
            r = cand.row
            bid = float(r["best_bid"])
            ask = float(r["best_offer"])
            mid = 0.5 * (bid + ask)
            side_str = "buy" if cand.side_sign > 0 else "sell"
            px = float(execution_price(bid, ask, side_str))
            mult = int(r["contract_size"])
            dte_val = int(r["dte"])
            dtes.append(dte_val)

            leg = OptionLeg(
                optionid=int(r["optionid"]),
                symbol=str(r.get("symbol", "")),
                cp_flag=str(r["cp_flag"]),
                am_settlement=int(r["am_settlement"]),
                exdate=pd.Timestamp(r["exdate"]),
                strike=float(r["strike"]),
                multiplier=mult,
                side_sign=cand.side_sign,
                role=cand.role,
                open_date=date,
                open_bid=bid,
                open_offer=ask,
                open_mid=mid,
                open_price=px,
                open_iv=float(r["impl_volatility"]) if pd.notna(r.get("impl_volatility")) else np.nan,
                open_delta=float(r["delta"]) if pd.notna(r.get("delta")) else np.nan,
                open_gamma=float(r["gamma"]) if pd.notna(r.get("gamma")) else np.nan,
                open_vega=float(r["vega"]) if pd.notna(r.get("vega")) else np.nan,
                open_theta=float(r["theta"]) if pd.notna(r.get("theta")) else np.nan,
                last_dte=dte_val,
            )
            legs.append(leg)

            entry_cf += -cand.side_sign * px * mult * qty
            entry_mid_val += cand.side_sign * mid * mult * qty
            entry_spread += 0.5 * (ask - bid) * mult * qty
            tot_delta += cand.side_sign * (0.0 if np.isnan(leg.open_delta) else leg.open_delta) * mult * qty
            tot_gamma += cand.side_sign * (0.0 if np.isnan(leg.open_gamma) else leg.open_gamma) * mult * qty
            tot_vega += cand.side_sign * (0.0 if np.isnan(leg.open_vega) else leg.open_vega) * mult * qty
            tot_theta += cand.side_sign * (0.0 if np.isnan(leg.open_theta) else leg.open_theta) * mult * qty

        entry_comm = len(legs) * qty * self.fee_per_contract
        cap_req = proposal.capital_per_unit * qty
        collat = proposal.collateral_per_unit * qty
        max_loss = None if proposal.max_loss_per_unit is None else proposal.max_loss_per_unit * qty
        max_prof = None if proposal.max_profit_per_unit is None else proposal.max_profit_per_unit * qty

        pos = Position(
            position_id=self._next_pos_id,
            strategy_name=self.strategy.name,
            strategy_type=self.strategy.spec.strategy_type,
            am_settlement=self.strategy.am_settlement,
            qty=qty,
            legs=legs,
            entry_date=date,
            entry_dte_front=min(dtes),
            entry_dte_back=max(dtes),
            entry_spot=float(daily_row["close"]),
            entry_regime=str(daily_row.get("vol_regime_trailing", "warmup")),
            entry_iv_30d=float(daily_row.get("atm_iv_30d", np.nan)),
            entry_vrp_trailing=float(daily_row.get("vrp_trailing_vol_30d", np.nan)),
            entry_term_slope_91_30=float(daily_row.get("iv_term_slope_91_30", np.nan)),
            capital_required=cap_req,
            collateral_locked=collat,
            max_loss=max_loss,
            max_profit=max_prof,
            entry_net_exec_per_unit=proposal.entry_net_exec_per_unit,
            entry_net_mid_per_unit=proposal.entry_net_mid_per_unit,
            entry_cash_flow=entry_cf,
            entry_mid_value=entry_mid_val,
            entry_commissions=entry_comm,
            entry_spread_cost=entry_spread,
            entry_delta=tot_delta,
            entry_gamma=tot_gamma,
            entry_vega=tot_vega,
            entry_theta=tot_theta,
        )
        self._next_pos_id += 1
        self.cash += entry_cf - entry_comm
        self.collateral_locked += collat
        self.open_positions.append(pos)
        self.strategy.mark_entered(date)
        return pos

    def _close_leg_at_expiry(
        self,
        pos: Position,
        leg: OptionLeg,
        settle_date: pd.Timestamp,
        settle_spot: float,
        source: str,
    ) -> None:
        intrinsic = _intrinsic_payoff(leg.cp_flag, leg.strike, settle_spot)
        cf = leg.side_sign * intrinsic * leg.multiplier * pos.qty
        leg.is_closed = True
        leg.close_date = settle_date
        leg.close_bid = intrinsic
        leg.close_offer = intrinsic
        leg.close_mid = intrinsic
        leg.close_price = intrinsic
        leg.close_reason = "expiry_settlement"
        leg.settlement_spot = settle_spot
        leg.settlement_source = source
        leg.in_the_money_at_expiry = intrinsic > 0.0
        pos.exit_cash_flow += cf
        pos.exit_mid_value += cf
        self.cash += cf

    def _close_leg_in_market(
        self,
        pos: Position,
        leg: OptionLeg,
        date: pd.Timestamp,
        reason: str,
    ) -> None:
        bid = leg.last_bid
        offer = leg.last_offer
        mid = leg.last_mid
        side_str = "sell" if leg.side_sign > 0 else "buy"
        px = float(execution_price(bid, offer, side_str))
        cf = leg.side_sign * px * leg.multiplier * pos.qty
        mid_val = leg.side_sign * mid * leg.multiplier * pos.qty
        comm = pos.qty * self.fee_per_contract
        slip = 0.5 * max(offer - bid, 0.0) * leg.multiplier * pos.qty
        # Exact spread cost relative to mid for executed fill
        if leg.side_sign > 0:
            slip = (mid - px) * leg.multiplier * pos.qty
        else:
            slip = (px - mid) * leg.multiplier * pos.qty

        leg.is_closed = True
        leg.close_date = date
        leg.close_bid = bid
        leg.close_offer = offer
        leg.close_mid = mid
        leg.close_price = px
        leg.close_reason = reason
        pos.exit_cash_flow += cf
        pos.exit_mid_value += mid_val
        pos.exit_commissions += comm
        pos.exit_spread_cost += slip
        self.cash += cf - comm

    def _finalize_position(
        self,
        pos: Position,
        date: pd.Timestamp,
        exit_spot: float,
        reason: str,
    ) -> None:
        pos.is_closed = True
        pos.status = "closed"
        pos.exit_date = date
        pos.exit_spot = exit_spot
        pos.exit_reason = reason
        self.collateral_locked -= pos.collateral_locked
        # Protect against tiny float drift around zero
        if abs(self.collateral_locked) < 1e-8:
            self.collateral_locked = 0.0
        pnl_net = (
            pos.entry_cash_flow
            + pos.exit_cash_flow
            - pos.entry_commissions
            - pos.exit_commissions
        )
        self.realized_pnl_net += pnl_net
        self.closed_positions.append(pos)

    def _close_remaining_legs(
        self,
        pos: Position,
        date: pd.Timestamp,
        exit_spot: float,
        reason: str,
    ) -> None:
        for leg in pos.legs:
            if not leg.is_closed:
                self._close_leg_in_market(pos, leg, date, reason)
        self._finalize_position(pos, date, exit_spot, reason)

    def settle_am_expiries(
        self,
        date: pd.Timestamp,
        spot_open_map: dict[pd.Timestamp, float],
        daily_row: pd.Series,
    ) -> None:
        """Settle AM-settled legs whose exdate <= date using spot_open SOQ proxy."""
        if self.strategy.am_settlement != 1:
            return
        still_open: list[Position] = []
        deferred_back_close: list[Position] = []
        for pos in self.open_positions:
            expired_any = False
            for leg in pos.legs:
                if not leg.is_closed and leg.exdate <= date:
                    ex_spot = spot_open_map.get(leg.exdate, float(daily_row["open"]))
                    self._close_leg_at_expiry(
                        pos, leg, date, ex_spot, source="spot_open_soq_proxy"
                    )
                    expired_any = True
            if all(l.is_closed for l in pos.legs):
                self._finalize_position(
                    pos,
                    date,
                    spot_open_map.get(date, float(daily_row["open"])),
                    "expiry_settlement",
                )
            elif expired_any and self.strategy.spec.exit.close_back_on_front_expiry:
                # Close back leg after today's chain marks load in Step 2 -> defer until after mark!
                deferred_back_close.append(pos)
                still_open.append(pos)
            else:
                still_open.append(pos)
        self.open_positions = still_open
        self._pending_back_close = deferred_back_close

    def update_marks(
        self,
        date: pd.Timestamp,
        quote_lookup: dict[int, tuple],
    ) -> None:
        """Update mark-to-market quotes for all open legs using day t chain."""
        for pos in self.open_positions:
            pos.holding_td += 1
            for leg in pos.legs:
                if leg.is_closed:
                    continue
                q = quote_lookup.get(leg.optionid)
                if q is not None:
                    bid, ask, mid, iv, delta, gamma, vega, theta, dte_val = q
                    # Accept valid non-negative quotes (worthless longs have bid=0.0!)
                    if bid >= 0.0 and ask >= bid and ask >= 0.0:
                        leg.last_quote_date = date
                        leg.last_bid = bid
                        leg.last_offer = ask
                        leg.last_mid = mid
                        leg.last_iv = iv
                        leg.last_delta = delta
                        leg.last_gamma = gamma
                        leg.last_vega = vega
                        leg.last_theta = theta
                        leg.last_dte = dte_val
                        leg.stale_mark_days = 0
                        continue
                leg.stale_mark_days += 1
                leg.total_stale_mark_days += 1
                leg.last_dte = max(leg.last_dte - 1, 0)

    def finalize_deferred_back_closes(
        self,
        date: pd.Timestamp,
        daily_row: pd.Series,
    ) -> None:
        """Close back leg of calendar spreads whose AM front leg settled this morning."""
        pending = getattr(self, "_pending_back_close", [])
        if not pending:
            return
        pending_ids = {p.position_id for p in pending}
        still_open: list[Position] = []
        for pos in self.open_positions:
            if pos.position_id in pending_ids:
                self._close_remaining_legs(
                    pos, date, float(daily_row["close"]), "front_expiry_close_back"
                )
            else:
                still_open.append(pos)
        self.open_positions = still_open
        self._pending_back_close = []

    def settle_pm_expiries(
        self,
        date: pd.Timestamp,
        spot_close_map: dict[pd.Timestamp, float],
        daily_row: pd.Series,
    ) -> None:
        """Settle PM-settled legs whose exdate <= date using spot_close on exdate."""
        if self.strategy.am_settlement != 0:
            return
        still_open: list[Position] = []
        for pos in self.open_positions:
            expired_any = False
            for leg in pos.legs:
                if not leg.is_closed and leg.exdate <= date:
                    ex_spot = spot_close_map.get(leg.exdate, float(daily_row["close"]))
                    self._close_leg_at_expiry(
                        pos, leg, date, ex_spot, source="spot_close"
                    )
                    expired_any = True
            if all(l.is_closed for l in pos.legs):
                self._finalize_position(
                    pos,
                    date,
                    spot_close_map.get(date, float(daily_row["close"])),
                    "expiry_settlement",
                )
            elif expired_any and self.strategy.spec.exit.close_back_on_front_expiry:
                self._close_remaining_legs(
                    pos, date, float(daily_row["close"]), "front_expiry_close_back"
                )
            else:
                still_open.append(pos)
        self.open_positions = still_open

    def evaluate_exits(self, date: pd.Timestamp, daily_row: pd.Series) -> None:
        still_open: list[Position] = []
        allow_stale = self.strategy.spec.exit.allow_stale_exit
        for pos in self.open_positions:
            reason = self.strategy.check_exit_signal(date, pos, daily_row)
            if reason is not None:
                if not allow_stale and any(
                    (not l.is_closed) and l.stale_mark_days > 0 for l in pos.legs
                ):
                    still_open.append(pos)
                    continue
                self._close_remaining_legs(pos, date, float(daily_row["close"]), reason)
            else:
                still_open.append(pos)
        self.open_positions = still_open

    def evaluate_entry(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> None:
        ok, reason = self.strategy.check_entry_signal(date, daily_row, self.open_positions)
        if not ok:
            if reason not in {"cadence_wait", "max_positions", "cooldown"}:
                self.skipped.append(
                    SkippedSignal(date, self.strategy.name, self.strategy.am_settlement, reason)
                )
            return

        proposal, sel_reason = self.strategy.select_trade(date, chain_df, daily_row)
        if proposal is None:
            self.skipped.append(
                SkippedSignal(date, self.strategy.name, self.strategy.am_settlement, sel_reason)
            )
            return

        eq_liq = self.current_equity_liq()
        bp = self.buying_power()
        qty = self.strategy.compute_quantity(proposal, buying_power=bp, equity_liq=eq_liq)
        if qty <= 0:
            self.skipped.append(
                SkippedSignal(
                    date,
                    self.strategy.name,
                    self.strategy.am_settlement,
                    "insufficient_capital",
                    detail=f"cap_unit={proposal.capital_per_unit:.0f},bp={bp:.0f}",
                )
            )
            return

        self._open_position(date, proposal, qty, daily_row)

    def close_all_sample_end(self, date: pd.Timestamp, daily_row: pd.Series) -> None:
        for pos in self.open_positions:
            self._close_remaining_legs(pos, date, float(daily_row["close"]), "sample_end")
        self.open_positions = []

    def record_daily_equity(self, date: pd.Timestamp, daily_row: pd.Series) -> None:
        open_mid = sum(p.current_mid_value() for p in self.open_positions)
        open_liq = sum(p.current_liq_value() for p in self.open_positions)
        eq_mid = self.cash + open_mid
        eq_liq = self.cash + open_liq
        unreal_liq = sum(p.total_unrealized_pnl_liq() for p in self.open_positions)
        unreal_mid = sum(p.total_unrealized_pnl_mid() for p in self.open_positions)

        # Accounting identity verification
        err_liq = abs(eq_liq - (self.initial_capital + self.realized_pnl_net + unreal_liq))
        err_mid = abs(eq_mid - (self.initial_capital + self.realized_pnl_net + unreal_mid))
        self.max_liq_identity_err = max(self.max_liq_identity_err, err_liq)
        self.max_cash_identity_err = max(self.max_cash_identity_err, err_mid)

        self.equity_rows.append(
            {
                "date": date,
                "spot_close": float(daily_row["close"]),
                "vol_regime_trailing": str(daily_row.get("vol_regime_trailing", "warmup")),
                "cash": self.cash,
                "collateral_locked": self.collateral_locked,
                "buying_power": self.buying_power(),
                "capital_employed": self.capital_employed(),
                "open_positions": len(self.open_positions),
                "open_mtm_mid": open_mid,
                "open_mtm_liq": open_liq,
                "realized_pnl_cum": self.realized_pnl_net,
                "unrealized_pnl_liq": unreal_liq,
                "equity_mid": eq_mid,
                "equity_liq": eq_liq,
            }
        )

    def build_result(self) -> BacktestResult:
        equity_df = pd.DataFrame(self.equity_rows)
        trades_df = pd.DataFrame([p.to_trade_record() for p in self.closed_positions])

        leg_rows = []
        for p in self.closed_positions:
            for l in p.legs:
                leg_rows.append(
                    {
                        "position_id": p.position_id,
                        "strategy_name": p.strategy_name,
                        "am_settlement": int(l.am_settlement),
                        "qty": p.qty,
                        "optionid": l.optionid,
                        "symbol": l.symbol,
                        "role": l.role,
                        "side_sign": l.side_sign,
                        "cp_flag": l.cp_flag,
                        "strike": l.strike,
                        "exdate": l.exdate,
                        "open_date": l.open_date,
                        "open_bid": l.open_bid,
                        "open_offer": l.open_offer,
                        "open_mid": l.open_mid,
                        "open_price": l.open_price,
                        "open_iv": l.open_iv,
                        "open_delta": l.open_delta,
                        "close_date": l.close_date,
                        "close_bid": l.close_bid,
                        "close_offer": l.close_offer,
                        "close_mid": l.close_mid,
                        "close_price": l.close_price,
                        "close_reason": l.close_reason,
                        "settlement_spot": l.settlement_spot,
                        "settlement_source": l.settlement_source,
                        "in_the_money_at_expiry": l.in_the_money_at_expiry,
                        "stale_mark_days": l.total_stale_mark_days,
                        "leg_pnl_exec_gross": (
                            l.side_sign * ((l.close_price or 0.0) - l.open_price) * l.multiplier * p.qty
                        ),
                    }
                )
        legs_df = pd.DataFrame(leg_rows)
        skipped_df = pd.DataFrame(
            [
                {
                    "date": s.date,
                    "strategy_name": s.strategy_name,
                    "am_settlement": int(s.am_settlement),
                    "reason": s.reason,
                    "detail": s.detail,
                }
                for s in self.skipped
            ]
        )

        # Final reconciliation check
        final_eq_liq = float(equity_df["equity_liq"].iloc[-1]) if not equity_df.empty else self.initial_capital
        sum_trades_net = float(trades_df["pnl_exec_net"].sum()) if not trades_df.empty else 0.0
        final_reconcile_err = abs((final_eq_liq - self.initial_capital) - sum_trades_net)
        accounting_check = {
            "passed": bool(
                self.max_liq_identity_err < 1e-5
                and self.max_cash_identity_err < 1e-5
                and final_reconcile_err < 1e-5
                and abs(self.collateral_locked) < 1e-5
                and len(self.open_positions) == 0
            ),
            "max_daily_liq_identity_err": float(self.max_liq_identity_err),
            "max_daily_mid_identity_err": float(self.max_cash_identity_err),
            "final_reconcile_err": float(final_reconcile_err),
            "residual_collateral_locked": float(self.collateral_locked),
            "residual_open_positions": int(len(self.open_positions)),
        }

        metrics = _compute_metrics(
            strategy_name=self.strategy.name,
            am_settlement=self.strategy.am_settlement,
            initial_capital=self.initial_capital,
            equity_df=equity_df,
            trades_df=trades_df,
            skipped_df=skipped_df,
        )

        return BacktestResult(
            strategy_name=self.strategy.name,
            strategy_type=self.strategy.spec.strategy_type,
            am_settlement=self.strategy.am_settlement,
            spec=self.strategy.spec,
            equity_curve=equity_df,
            trades=trades_df,
            legs=legs_df,
            skipped_signals=skipped_df,
            metrics=metrics,
            accounting_check=accounting_check,
        )


def _iter_parquet_days(
    am_settlement: int,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[list[str]] = None,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Stream ndx_options_research.parquet one complete trading day at a time.

    Uses a carry buffer so dates split across adjacent Parquet row groups are
    reassembled before yielding.
    """
    path = PROCESSED_FILES["ndx_options_research"]
    dataset = ds.dataset(path, format="parquet")
    schema_names = set(dataset.schema.names)
    use_cols = [c for c in (columns or REQUIRED_OPTION_COLUMNS) if c in schema_names]

    flt = ds.field("am_settlement") == int(am_settlement)
    if start_date is not None:
        flt = flt & (ds.field("date") >= pd.Timestamp(start_date))
    if end_date is not None:
        flt = flt & (ds.field("date") <= pd.Timestamp(end_date))

    scanner = dataset.scanner(columns=use_cols, filter=flt, batch_size=250_000)
    carry: Optional[pd.DataFrame] = None
    last_yielded: Optional[pd.Timestamp] = None

    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        df = batch.to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
            carry = None
        # Keep the last date in carry in case it continues into the next batch.
        max_dt = df["date"].max()
        is_last = df["date"] == max_dt
        carry = df.loc[is_last].copy()
        ready = df.loc[~is_last]
        if not ready.empty:
            for dt, g in ready.groupby("date", sort=True):
                ts = pd.Timestamp(dt)
                if last_yielded is not None and ts < last_yielded:
                    raise RuntimeError(
                        f"Parquet stream is not sorted by date: saw {ts} after {last_yielded}"
                    )
                last_yielded = ts
                yield ts, g

    if carry is not None and not carry.empty:
        for dt, g in carry.groupby("date", sort=True):
            yield pd.Timestamp(dt), g


def _build_quote_lookup(day_df: pd.DataFrame, active_ids: set[int]) -> dict[int, tuple]:
    """Build fast O(len(active_ids)) quote lookup dictionary for open optionids."""
    if not active_ids:
        return {}
    sub = day_df[day_df["optionid"].isin(active_ids)]
    if sub.empty:
        return {}
    lookup: dict[int, tuple] = {}
    cols = sub[
        [
            "optionid",
            "best_bid",
            "best_offer",
            "mid",
            "impl_volatility",
            "delta",
            "gamma",
            "vega",
            "theta",
            "dte",
        ]
    ].itertuples(index=False, name=None)
    for oid, bid, ask, mid, iv, delta, gamma, vega, theta, dte_val in cols:
        b = float(bid)
        a = float(ask)
        m = float(mid) if pd.notna(mid) else 0.5 * (b + a)
        lookup[int(oid)] = (
            b,
            a,
            m,
            float(iv) if pd.notna(iv) else np.nan,
            float(delta) if pd.notna(delta) else np.nan,
            float(gamma) if pd.notna(gamma) else np.nan,
            float(vega) if pd.notna(vega) else np.nan,
            float(theta) if pd.notna(theta) else np.nan,
            int(dte_val),
        )
    return lookup


class BacktestEngine:
    """Memory-safe, streaming multi-strategy backtesting engine for NDX options.

    Enforces strict AM (`NDX`, `am_settlement=1`) vs PM (`NDXP`, `am_settlement=0`)
    separation and conservative quote fills (buy at `best_offer`, sell at `best_bid`).
    """

    def __init__(
        self,
        daily_features: pd.DataFrame,
        spot_daily: pd.DataFrame,
    ) -> None:
        self.daily_features = daily_features.sort_values("date").copy()
        self.daily_features["date"] = pd.to_datetime(self.daily_features["date"])
        self.daily_by_date: dict[pd.Timestamp, pd.Series] = {
            pd.Timestamp(r["date"]): r for _, r in self.daily_features.iterrows()
        }
        sd = spot_daily.sort_values("date").copy()
        sd["date"] = pd.to_datetime(sd["date"])
        self.spot_open_map: dict[pd.Timestamp, float] = dict(zip(sd["date"], sd["open"].astype(float)))
        self.spot_close_map: dict[pd.Timestamp, float] = dict(zip(sd["date"], sd["close"].astype(float)))

    def run_on_stream(
        self,
        strategies: list[OptionStrategy],
        day_stream: Iterable[tuple[pd.Timestamp, pd.DataFrame]],
        final_date: Optional[pd.Timestamp] = None,
    ) -> dict[str, BacktestResult]:
        """Run one or more strategies sharing identical am_settlement over an injected day stream."""
        if not strategies:
            return {}
        settlements = {s.am_settlement for s in strategies}
        if len(settlements) != 1:
            raise ValueError(
                f"Cannot mix AM and PM strategies in a single stream pass; got {settlements}."
            )
        names = [s.name for s in strategies]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate strategy names supplied: {names}")

        books = [_StrategyBook(s) for s in strategies]
        last_dt: Optional[pd.Timestamp] = None
        last_row: Optional[pd.Series] = None

        for dt, day_df in day_stream:
            ts = pd.Timestamp(dt)
            daily_row = self.daily_by_date.get(ts)
            if daily_row is None:
                continue
            last_dt = ts
            last_row = daily_row

            # 1) AM expiration settlement happens Friday morning at open (SOQ proxy)
            for b in books:
                b.settle_am_expiries(ts, self.spot_open_map, daily_row)

            # 2) Mark all still-open legs against day t quotes
            active_ids: set[int] = set()
            for b in books:
                for pos in b.open_positions:
                    for leg in pos.legs:
                        if not leg.is_closed:
                            active_ids.add(leg.optionid)
            quote_lookup = _build_quote_lookup(day_df, active_ids)
            for b in books:
                b.update_marks(ts, quote_lookup)
                b.finalize_deferred_back_closes(ts, daily_row)

            # 3) PM expiration settlement happens at close of exdate
            for b in books:
                b.settle_pm_expiries(ts, self.spot_close_map, daily_row)

            # 4) Strategy exit rules (profit target, stop loss, min DTE, max holding td)
            for b in books:
                b.evaluate_exits(ts, daily_row)

            # 5) Strategy entry rules & contract selection (skip final sample date)
            is_final = final_date is not None and ts >= final_date
            if not is_final:
                for b in books:
                    b.evaluate_entry(ts, day_df, daily_row)

            # 6) Daily equity snapshot (exact identity check)
            for b in books:
                b.record_daily_equity(ts, daily_row)

        # 7) Sample-end closeout so all PnL reconciles to cash/trades
        if last_dt is not None and last_row is not None:
            any_open = any(len(b.open_positions) > 0 for b in books)
            if any_open:
                for b in books:
                    b.close_all_sample_end(last_dt, last_row)
                    # Replace final equity row with post-closeout snapshot
                    if b.equity_rows:
                        b.equity_rows.pop()
                    b.record_daily_equity(last_dt, last_row)

        return {b.strategy.name: b.build_result() for b in books}

    def run_multi(
        self,
        strategies: list[OptionStrategy],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict[str, BacktestResult]:
        """Stream ndx_options_research.parquet once for a homogeneous AM or PM strategy list."""
        if not strategies:
            return {}
        settlements = {s.am_settlement for s in strategies}
        if len(settlements) != 1:
            raise ValueError(
                "Use run_all() when supplying both AM (am_settlement=1) and PM (am_settlement=0) strategies."
            )
        am_flag = next(iter(settlements))
        dates = self.daily_features["date"]
        if start_date is not None:
            dates = dates[dates >= pd.Timestamp(start_date)]
        if end_date is not None:
            dates = dates[dates <= pd.Timestamp(end_date)]
        final_dt = pd.Timestamp(dates.max()) if not dates.empty else None

        stream = _iter_parquet_days(am_flag, start_date=start_date, end_date=end_date)
        return self.run_on_stream(strategies, stream, final_date=final_dt)

    def run_single(
        self,
        strategy: OptionStrategy,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> BacktestResult:
        return self.run_multi([strategy], start_date=start_date, end_date=end_date)[strategy.name]

    def run_all(
        self,
        strategies: list[OptionStrategy],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict[str, BacktestResult]:
        """Execute AM and PM strategies in strictly separate streaming passes."""
        pm_strats = [s for s in strategies if s.am_settlement == 0]
        am_strats = [s for s in strategies if s.am_settlement == 1]
        out: dict[str, BacktestResult] = {}
        if pm_strats:
            out.update(self.run_multi(pm_strats, start_date=start_date, end_date=end_date))
        if am_strats:
            out.update(self.run_multi(am_strats, start_date=start_date, end_date=end_date))
        return out
