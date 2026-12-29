"""Reusable options strategy definitions for Phase 10 backtesting.

Implements the four core NDX options strategies:
1. LongStraddleStrategy   (long ATM call + long ATM put, same expiry)
2. VerticalSpreadStrategy (bull_call_debit, bear_put_debit, bull_put_credit, bear_call_credit)
3. CalendarSpreadStrategy (short front-month + long back-month, matched strike & C/P)
4. IronCondorStrategy     (short OTM put spread + short OTM call spread, same expiry)

Every leg is priced strictly from original WRDS quotes using
`src.calculations.execution_price` (buy at ask, sell at bid) and strictly
separated by `am_settlement` (1 = AM NDX, 0 = PM NDXP).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from src.calculations import execution_price
from src.backtest.models import (
    CapitalRules,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    Position,
    SizingRules,
    StrategySpec,
    settlement_label,
)

VerticalVariant = Literal[
    "bull_call_debit",
    "bear_put_debit",
    "bull_put_credit",
    "bear_call_credit",
]


@dataclass
class SelectedLegCandidate:
    """Pre-sizing option leg selected from a single-day chain slice."""

    row: pd.Series
    side_sign: int  # +1 long, -1 short
    role: str


@dataclass
class TradeProposal:
    """Constructed multi-leg trade proposal ready for sizing and capital check."""

    legs: list[SelectedLegCandidate]
    entry_net_exec_per_unit: float  # >0 debit paid, <0 credit received
    entry_net_mid_per_unit: float
    capital_per_unit: float  # economic capital required per 1 contract ($ incl. multiplier)
    collateral_per_unit: float  # Reg-T margin held against cash per 1 contract (0 for debits)
    max_loss_per_unit: Optional[float]
    max_profit_per_unit: Optional[float]
    multiplier: int


def _expiration_doc(am_settlement: int, is_calendar: bool = False) -> str:
    if am_settlement == 1:
        base = "Cash-settled to AM SOQ proxy (spot_daily.open on exdate); last trading day dte=1"
    else:
        base = "Cash-settled to PM close (spot_daily.close on exdate); last trading day dte=0"
    if is_calendar:
        return base + "; if held to front expiry, settle short front leg & close back leg at bid"
    return base


def _filter_tradable_quotes(chain_df: pd.DataFrame, sel: ContractSelectionRules) -> pd.DataFrame:
    """Apply non-destructive entry eligibility filters without modifying raw quotes."""
    if chain_df.empty:
        return chain_df
    mask = pd.Series(True, index=chain_df.index)
    if "flag_neg_bid_or_offer" in chain_df.columns:
        mask &= ~chain_df["flag_neg_bid_or_offer"].fillna(False)
    if "flag_ask_le_bid" in chain_df.columns and sel.require_valid_spread:
        mask &= ~chain_df["flag_ask_le_bid"].fillna(False)
    if sel.require_positive_bid:
        mask &= chain_df["best_bid"] > 0.0
    if sel.require_valid_spread:
        mask &= chain_df["best_offer"] > chain_df["best_bid"]
    if sel.require_non_null_iv:
        mask &= chain_df["impl_volatility"].notna() & chain_df["delta"].notna()
    if sel.min_open_interest > 0:
        mask &= chain_df["open_interest"].fillna(0) >= sel.min_open_interest
    if sel.min_volume > 0:
        mask &= chain_df["volume"].fillna(0) >= sel.min_volume
    if sel.max_rel_spread is not None:
        mid = 0.5 * (chain_df["best_bid"] + chain_df["best_offer"])
        rspd = (chain_df["best_offer"] - chain_df["best_bid"]) / np.maximum(mid, 1e-12)
        mask &= (mid > 0.0) & (rspd <= sel.max_rel_spread)
    return chain_df.loc[mask]


def _pick_expiry(
    df: pd.DataFrame,
    min_dte: int,
    max_dte: int,
    target_dte: int,
) -> Optional[pd.Timestamp]:
    """Return the expiry inside [min_dte, max_dte] closest to target_dte."""
    sub = df[(df["dte"] >= min_dte) & (df["dte"] <= max_dte)]
    if sub.empty:
        return None
    ex_dte = sub[["exdate", "dte"]].drop_duplicates("exdate").copy()
    ex_dte["dist"] = (ex_dte["dte"] - target_dte).abs()
    ex_dte = ex_dte.sort_values(["dist", "exdate"])
    return pd.Timestamp(ex_dte["exdate"].iloc[0])


def _pick_by_delta(
    df: pd.DataFrame,
    cp_flag: str,
    target_abs_delta: float,
    min_strike: Optional[float] = None,
    max_strike: Optional[float] = None,
) -> Optional[pd.Series]:
    """Pick contract of given type closest to target |delta| within optional strike bounds."""
    sub = df[df["cp_flag"] == cp_flag]
    if min_strike is not None:
        sub = sub[sub["strike"] > min_strike]
    if max_strike is not None:
        sub = sub[sub["strike"] < max_strike]
    if sub.empty:
        return None
    dist = (sub["delta"].abs() - target_abs_delta).abs()
    idx = dist.idxmin()
    return sub.loc[idx]


def _pick_strike_near(
    df: pd.DataFrame,
    cp_flag: str,
    target_strike: float,
    min_strike: Optional[float] = None,
    max_strike: Optional[float] = None,
) -> Optional[pd.Series]:
    """Pick contract of given type closest to a target strike."""
    sub = df[df["cp_flag"] == cp_flag]
    if min_strike is not None:
        sub = sub[sub["strike"] > min_strike]
    if max_strike is not None:
        sub = sub[sub["strike"] < max_strike]
    if sub.empty:
        return None
    idx = (sub["strike"] - target_strike).abs().idxmin()
    return sub.loc[idx]


def _build_proposal(
    legs: list[SelectedLegCandidate],
    capital_per_unit: float,
    collateral_per_unit: float,
    max_loss_per_unit: Optional[float],
    max_profit_per_unit: Optional[float],
) -> TradeProposal:
    multiplier = int(legs[0].row["contract_size"])
    net_exec = 0.0
    net_mid = 0.0
    for leg in legs:
        side_str = "buy" if leg.side_sign > 0 else "sell"
        px = float(execution_price(leg.row["best_bid"], leg.row["best_offer"], side_str))
        mid = float(0.5 * (leg.row["best_bid"] + leg.row["best_offer"]))
        net_exec += leg.side_sign * px
        net_mid += leg.side_sign * mid
    return TradeProposal(
        legs=legs,
        entry_net_exec_per_unit=net_exec,
        entry_net_mid_per_unit=net_mid,
        capital_per_unit=float(capital_per_unit),
        collateral_per_unit=float(collateral_per_unit),
        max_loss_per_unit=None if max_loss_per_unit is None else float(max_loss_per_unit),
        max_profit_per_unit=None if max_profit_per_unit is None else float(max_profit_per_unit),
        multiplier=multiplier,
    )


def _reference_forward(slice_df: pd.DataFrame, daily_row: pd.Series) -> float:
    if "forward_price_om" in slice_df.columns:
        vals = slice_df["forward_price_om"].dropna()
        if not vals.empty:
            return float(vals.iloc[0])
    return float(daily_row["close"])


class OptionStrategy(ABC):
    """Abstract base class for reusable NDX options strategies."""

    def __init__(self, spec: StrategySpec) -> None:
        self.spec = spec
        self._last_entry_date: Optional[pd.Timestamp] = None
        self._last_entry_period: Optional[tuple[int, int]] = None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def am_settlement(self) -> int:
        return int(self.spec.am_settlement)

    def reset(self) -> None:
        self._last_entry_date = None
        self._last_entry_period = None

    def mark_entered(self, date: pd.Timestamp) -> None:
        self._last_entry_date = date
        if self.spec.entry.frequency == "monthly":
            self._last_entry_period = (date.year, date.month)
        elif self.spec.entry.frequency in {"weekly", "biweekly"}:
            iso = date.isocalendar()
            self._last_entry_period = (int(iso.year), int(iso.week))

    def check_entry_signal(
        self,
        date: pd.Timestamp,
        daily_row: pd.Series,
        open_positions: list[Position],
    ) -> tuple[bool, str]:
        """Evaluate zero-lookahead cadence and market-feature entry filters."""
        e = self.spec.entry
        if len(open_positions) >= e.max_concurrent_positions:
            return False, "max_positions"

        if self._last_entry_date is not None:
            cal_gap = (date - self._last_entry_date).days
            if cal_gap < e.min_days_between_entries:
                return False, "cooldown"

        if e.frequency == "monthly":
            if self._last_entry_period == (date.year, date.month):
                return False, "cadence_wait"
        elif e.frequency == "weekly":
            iso = date.isocalendar()
            if e.rebalance_weekday is not None and date.weekday() != e.rebalance_weekday:
                return False, "cadence_wait"
            if self._last_entry_period == (int(iso.year), int(iso.week)):
                return False, "cadence_wait"
        elif e.frequency == "biweekly":
            if e.rebalance_weekday is not None and date.weekday() != e.rebalance_weekday:
                return False, "cadence_wait"
            if self._last_entry_date is not None and (date - self._last_entry_date).days < 12:
                return False, "cadence_wait"

        # Regime & trailing feature gates
        regime = str(daily_row.get("vol_regime_trailing", "warmup"))
        if e.allowed_vol_regimes is not None and regime not in e.allowed_vol_regimes:
            return False, "regime_filter"

        checks = [
            ("atm_iv_30d", e.min_iv_30d, e.max_iv_30d),
            ("iv_30d_pct_rank_252d", e.min_iv_pct_rank, e.max_iv_pct_rank),
            ("vrp_trailing_vol_30d", e.min_vrp_trailing, e.max_vrp_trailing),
            ("iv_term_slope_91_30", e.min_term_slope_91_30, e.max_term_slope_91_30),
        ]
        for col, lo, hi in checks:
            if lo is None and hi is None:
                continue
            val = daily_row.get(col, np.nan)
            if pd.isna(val):
                return False, f"missing_{col}"
            if lo is not None and float(val) < lo:
                return False, f"below_{col}"
            if hi is not None and float(val) > hi:
                return False, f"above_{col}"

        for col, (lo, hi) in e.feature_bounds.items():
            val = daily_row.get(col, np.nan)
            if pd.isna(val):
                return False, f"missing_{col}"
            if lo is not None and float(val) < lo:
                return False, f"below_{col}"
            if hi is not None and float(val) > hi:
                return False, f"above_{col}"

        return True, "ok"

    def check_exit_signal(
        self,
        date: pd.Timestamp,
        position: Position,
        daily_row: pd.Series,
    ) -> Optional[str]:
        """Evaluate profit target, stop loss, min DTE, and max holding period."""
        x = self.spec.exit

        if x.min_dte is not None and position.min_open_dte() <= x.min_dte:
            return "time_min_dte"
        if x.max_holding_td is not None and position.holding_td >= x.max_holding_td:
            return "time_max_hold"

        pnl_liq = position.total_unrealized_pnl_liq()

        if x.profit_target_pct is not None:
            denom = self._basis_dollars(position, x.profit_target_basis)
            if denom is not None and denom > 0 and pnl_liq >= x.profit_target_pct * denom:
                return "profit_target"

        if x.stop_loss_pct is not None:
            denom = self._basis_dollars(position, x.stop_loss_basis)
            if denom is not None and denom > 0 and pnl_liq <= -x.stop_loss_pct * denom:
                return "stop_loss"

        return None

    @staticmethod
    def _basis_dollars(position: Position, basis: str) -> Optional[float]:
        if basis == "debit":
            return position.initial_debit_dollars
        if basis == "credit":
            return position.initial_credit_dollars
        if basis == "max_profit":
            return position.max_profit
        if basis == "max_loss":
            return position.max_loss
        raise ValueError(f"Unknown exit basis {basis!r}")

    def compute_quantity(
        self,
        proposal: TradeProposal,
        buying_power: float,
        equity_liq: float,
    ) -> int:
        """Return integer contract quantity using StrategySpec.sizing."""
        s = self.spec.sizing
        if s.mode == "fixed_contracts":
            qty = int(s.fixed_contracts)
        elif s.mode == "capital_fraction":
            if proposal.capital_per_unit <= 0:
                return 0
            budget = s.capital_fraction * max(equity_liq, 0.0)
            qty = int(np.floor(budget / proposal.capital_per_unit))
        elif s.mode == "risk_budget":
            risk_unit = proposal.max_loss_per_unit or proposal.capital_per_unit
            if risk_unit <= 0:
                return 0
            budget = s.risk_pct * max(equity_liq, 0.0)
            qty = int(np.floor(budget / risk_unit))
        elif s.mode == "vega_target":
            net_vega = sum(
                leg.side_sign * float(leg.row.get("vega", 0.0) or 0.0) for leg in proposal.legs
            )
            vega_dollars = abs(net_vega) * proposal.multiplier
            if vega_dollars <= 1e-9:
                return 0
            qty = int(np.floor(s.target_vega_dollars / vega_dollars))
        else:
            raise ValueError(f"Unknown sizing mode {s.mode!r}")

        qty = min(qty, s.max_contracts)
        if qty <= 0:
            return 0

        # Hard buying-power affordability cap (including entry commissions)
        comm_per_unit = len(proposal.legs) * self.spec.capital.fee_per_contract
        cash_drain_per_unit = proposal.capital_per_unit + comm_per_unit
        if cash_drain_per_unit > 0:
            affordable = int(np.floor(max(buying_power, 0.0) / cash_drain_per_unit))
            qty = min(qty, affordable)
        return max(qty, 0)

    @abstractmethod
    def select_trade(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> tuple[Optional[TradeProposal], str]:
        """Select contracts from the settlement-filtered day chain."""


class LongStraddleStrategy(OptionStrategy):
    """Long ATM Call + Long ATM Put at identical strike and expiration."""

    def __init__(
        self,
        am_settlement: Literal[0, 1],
        name: Optional[str] = None,
        entry: Optional[EntryRules] = None,
        selection: Optional[ContractSelectionRules] = None,
        exit: Optional[ExitRules] = None,
        sizing: Optional[SizingRules] = None,
        initial_capital: float = 1_000_000.0,
        fee_per_contract: float = 0.0,
    ) -> None:
        sl = settlement_label(am_settlement)
        spec = StrategySpec(
            name=name or f"long_straddle_{sl}",
            strategy_type="long_straddle",
            am_settlement=am_settlement,
            description="Long ATM call + long ATM put, same strike & expiry; fully paid debit.",
            entry=entry or EntryRules(frequency="monthly", max_concurrent_positions=1),
            selection=selection
            or ContractSelectionRules(target_dte=30, min_dte=21, max_dte=45, max_rel_spread=1.0),
            exit=exit
            or ExitRules(
                profit_target_pct=0.50,
                profit_target_basis="debit",
                stop_loss_pct=0.40,
                stop_loss_basis="debit",
                min_dte=7,
            ),
            sizing=sizing or SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
                capital_formula="(call_ask + put_ask) * 100 * qty",
                expiration_rule=_expiration_doc(am_settlement),
            ),
        )
        super().__init__(spec)

    def select_trade(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> tuple[Optional[TradeProposal], str]:
        elig = _filter_tradable_quotes(chain_df, self.spec.selection)
        exdate = _pick_expiry(
            elig,
            self.spec.selection.min_dte,
            self.spec.selection.max_dte,
            self.spec.selection.target_dte,
        )
        if exdate is None:
            return None, "no_expiry_in_window"

        slc = elig[elig["exdate"] == exdate]
        calls = slc[slc["cp_flag"] == "C"]
        puts = slc[slc["cp_flag"] == "P"]
        common_strikes = np.intersect1d(calls["strike"].to_numpy(), puts["strike"].to_numpy())
        if len(common_strikes) == 0:
            return None, "no_common_atm_strike"

        fwd = _reference_forward(slc, daily_row)
        k_atm = float(common_strikes[int(np.argmin(np.abs(common_strikes - fwd)))])
        c_row = calls[calls["strike"] == k_atm].iloc[0]
        p_row = puts[puts["strike"] == k_atm].iloc[0]

        legs = [
            SelectedLegCandidate(c_row, +1, "long_call"),
            SelectedLegCandidate(p_row, +1, "long_put"),
        ]
        mult = int(c_row["contract_size"])
        debit_per_unit = float(c_row["best_offer"] + p_row["best_offer"])
        if debit_per_unit <= 0:
            return None, "non_positive_debit"
        cap = debit_per_unit * mult
        return (
            _build_proposal(
                legs=legs,
                capital_per_unit=cap,
                collateral_per_unit=0.0,  # debit already paid from cash
                max_loss_per_unit=cap,
                max_profit_per_unit=None,  # unbounded upside
            ),
            "ok",
        )


class VerticalSpreadStrategy(OptionStrategy):
    """Defined-risk vertical spread supporting all 4 debit/credit variants."""

    def __init__(
        self,
        am_settlement: Literal[0, 1],
        variant: VerticalVariant = "bull_put_credit",
        long_delta: Optional[float] = None,
        short_delta: Optional[float] = None,
        wing_width_pct: Optional[float] = None,
        wing_width_pts: Optional[float] = None,
        name: Optional[str] = None,
        entry: Optional[EntryRules] = None,
        selection: Optional[ContractSelectionRules] = None,
        exit: Optional[ExitRules] = None,
        sizing: Optional[SizingRules] = None,
        initial_capital: float = 1_000_000.0,
        fee_per_contract: float = 0.0,
    ) -> None:
        defaults = {
            "bull_put_credit": ("P", True, 0.15, 0.30),
            "bear_call_credit": ("C", True, 0.15, 0.30),
            "bull_call_debit": ("C", False, 0.50, 0.25),
            "bear_put_debit": ("P", False, 0.50, 0.25),
        }
        if variant not in defaults:
            raise ValueError(f"Unknown vertical variant {variant!r}")
        cp_flag, is_credit, def_ld, def_sd = defaults[variant]
        self.variant = variant
        self.is_credit = is_credit
        self.long_delta = def_ld if long_delta is None else float(long_delta)
        self.short_delta = def_sd if short_delta is None else float(short_delta)
        self.wing_width_pct = wing_width_pct
        self.wing_width_pts = wing_width_pts

        sl = settlement_label(am_settlement)
        if is_credit:
            cap_formula = "(width - net_credit) * 100 * qty [Reg-T collateral=width*100*qty]"
            def_exit = ExitRules(
                profit_target_pct=0.50,
                profit_target_basis="credit",
                stop_loss_pct=2.00,
                stop_loss_basis="credit",
                min_dte=7,
            )
        else:
            cap_formula = "net_debit * 100 * qty"
            def_exit = ExitRules(
                profit_target_pct=0.60,
                profit_target_basis="max_profit",
                stop_loss_pct=0.50,
                stop_loss_basis="debit",
                min_dte=7,
            )

        spec = StrategySpec(
            name=name or f"{variant}_{sl}",
            strategy_type=f"vertical_{variant}",
            am_settlement=am_settlement,
            description=f"{variant.replace('_', ' ').title()} vertical spread (same expiry).",
            entry=entry or EntryRules(frequency="monthly", max_concurrent_positions=1),
            selection=selection
            or ContractSelectionRules(
                target_dte=30,
                min_dte=21,
                max_dte=45,
                cp_flag=cp_flag,  # type: ignore[arg-type]
                max_rel_spread=1.0,
            ),
            exit=exit or def_exit,
            sizing=sizing or SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
                capital_formula=cap_formula,
                expiration_rule=_expiration_doc(am_settlement),
            ),
            extra_params={
                "variant": variant,
                "long_delta": self.long_delta,
                "short_delta": self.short_delta,
                "wing_width_pct": self.wing_width_pct,
                "wing_width_pts": self.wing_width_pts,
            },
        )
        super().__init__(spec)

    def select_trade(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> tuple[Optional[TradeProposal], str]:
        elig = _filter_tradable_quotes(chain_df, self.spec.selection)
        exdate = _pick_expiry(
            elig,
            self.spec.selection.min_dte,
            self.spec.selection.max_dte,
            self.spec.selection.target_dte,
        )
        if exdate is None:
            return None, "no_expiry_in_window"

        slc = elig[elig["exdate"] == exdate]
        fwd = _reference_forward(slc, daily_row)
        cp = self.spec.selection.cp_flag

        if self.variant == "bull_put_credit":
            short_row = _pick_by_delta(slc, "P", self.short_delta)
            if short_row is None:
                return None, "missing_short_leg"
            if self.wing_width_pts is not None:
                target_k = float(short_row["strike"]) - self.wing_width_pts
                long_row = _pick_strike_near(
                    slc, "P", target_k, max_strike=float(short_row["strike"])
                )
            elif self.wing_width_pct is not None:
                target_k = float(short_row["strike"]) - self.wing_width_pct * fwd
                long_row = _pick_strike_near(
                    slc, "P", target_k, max_strike=float(short_row["strike"])
                )
            else:
                long_row = _pick_by_delta(
                    slc, "P", self.long_delta, max_strike=float(short_row["strike"])
                )
        elif self.variant == "bear_call_credit":
            short_row = _pick_by_delta(slc, "C", self.short_delta)
            if short_row is None:
                return None, "missing_short_leg"
            if self.wing_width_pts is not None:
                target_k = float(short_row["strike"]) + self.wing_width_pts
                long_row = _pick_strike_near(
                    slc, "C", target_k, min_strike=float(short_row["strike"])
                )
            elif self.wing_width_pct is not None:
                target_k = float(short_row["strike"]) + self.wing_width_pct * fwd
                long_row = _pick_strike_near(
                    slc, "C", target_k, min_strike=float(short_row["strike"])
                )
            else:
                long_row = _pick_by_delta(
                    slc, "C", self.long_delta, min_strike=float(short_row["strike"])
                )
        elif self.variant == "bull_call_debit":
            long_row = _pick_by_delta(slc, "C", self.long_delta)
            if long_row is None:
                return None, "missing_long_leg"
            if self.wing_width_pts is not None:
                target_k = float(long_row["strike"]) + self.wing_width_pts
                short_row = _pick_strike_near(
                    slc, "C", target_k, min_strike=float(long_row["strike"])
                )
            elif self.wing_width_pct is not None:
                target_k = float(long_row["strike"]) + self.wing_width_pct * fwd
                short_row = _pick_strike_near(
                    slc, "C", target_k, min_strike=float(long_row["strike"])
                )
            else:
                short_row = _pick_by_delta(
                    slc, "C", self.short_delta, min_strike=float(long_row["strike"])
                )
        else:  # bear_put_debit
            long_row = _pick_by_delta(slc, "P", self.long_delta)
            if long_row is None:
                return None, "missing_long_leg"
            if self.wing_width_pts is not None:
                target_k = float(long_row["strike"]) - self.wing_width_pts
                short_row = _pick_strike_near(
                    slc, "P", target_k, max_strike=float(long_row["strike"])
                )
            elif self.wing_width_pct is not None:
                target_k = float(long_row["strike"]) - self.wing_width_pct * fwd
                short_row = _pick_strike_near(
                    slc, "P", target_k, max_strike=float(long_row["strike"])
                )
            else:
                short_row = _pick_by_delta(
                    slc, "P", self.short_delta, max_strike=float(long_row["strike"])
                )

        if long_row is None or short_row is None:
            return None, "missing_paired_leg"
        if float(long_row["strike"]) == float(short_row["strike"]):
            return None, "degenerate_strikes"

        mult = int(long_row["contract_size"])
        width = abs(float(short_row["strike"]) - float(long_row["strike"])) * mult
        legs = [
            SelectedLegCandidate(long_row, +1, f"long_{cp.lower()}"),
            SelectedLegCandidate(short_row, -1, f"short_{cp.lower()}"),
        ]

        if self.is_credit:
            net_credit = float(short_row["best_bid"] - long_row["best_offer"])
            if net_credit <= 0.0:
                return None, "non_positive_credit"
            credit_dollars = net_credit * mult
            if credit_dollars >= width:
                return None, "inverted_credit_ge_width"
            max_loss = width - credit_dollars
            return (
                _build_proposal(
                    legs=legs,
                    capital_per_unit=max_loss,
                    collateral_per_unit=width,
                    max_loss_per_unit=max_loss,
                    max_profit_per_unit=credit_dollars,
                ),
                "ok",
            )

        net_debit = float(long_row["best_offer"] - short_row["best_bid"])
        if net_debit <= 0.0:
            return None, "non_positive_debit"
        debit_dollars = net_debit * mult
        if debit_dollars >= width:
            return None, "debit_ge_width"
        return (
            _build_proposal(
                legs=legs,
                capital_per_unit=debit_dollars,
                collateral_per_unit=0.0,
                max_loss_per_unit=debit_dollars,
                max_profit_per_unit=width - debit_dollars,
            ),
            "ok",
        )


class CalendarSpreadStrategy(OptionStrategy):
    """Long back-month + short front-month at identical strike, C/P, and settlement."""

    def __init__(
        self,
        am_settlement: Literal[0, 1],
        cp_flag: Literal["C", "P"] = "C",
        name: Optional[str] = None,
        entry: Optional[EntryRules] = None,
        selection: Optional[ContractSelectionRules] = None,
        exit: Optional[ExitRules] = None,
        sizing: Optional[SizingRules] = None,
        initial_capital: float = 1_000_000.0,
        fee_per_contract: float = 0.0,
    ) -> None:
        sl = settlement_label(am_settlement)
        type_lbl = "call" if cp_flag == "C" else "put"
        spec = StrategySpec(
            name=name or f"{type_lbl}_calendar_{sl}",
            strategy_type=f"{type_lbl}_calendar",
            am_settlement=am_settlement,
            description=f"Short front (~30d) + long back (~60d) ATM {type_lbl} calendar spread.",
            entry=entry or EntryRules(frequency="monthly", max_concurrent_positions=1),
            selection=selection
            or ContractSelectionRules(
                target_dte=30,
                min_dte=20,
                max_dte=40,
                back_target_dte=60,
                back_min_dte=50,
                back_max_dte=85,
                min_dte_gap=20,
                cp_flag=cp_flag,
                max_rel_spread=1.0,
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
            sizing=sizing or SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
                capital_formula="max(back_ask - front_bid, 0) * 100 * qty [Reg-T debit calendar]",
                expiration_rule=_expiration_doc(am_settlement, is_calendar=True),
            ),
            extra_params={"cp_flag": cp_flag},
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
        elig = elig[elig["cp_flag"] == sel.cp_flag]
        if elig.empty:
            return None, "no_eligible_contracts"

        front_ex = _pick_expiry(elig, sel.min_dte, sel.max_dte, sel.target_dte)
        if front_ex is None:
            return None, "no_front_expiry"

        front_df = elig[elig["exdate"] == front_ex]
        front_dte = int(front_df["dte"].iloc[0])

        b_min = max(sel.back_min_dte or (sel.target_dte + 20), front_dte + sel.min_dte_gap)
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
        k_atm = float(common_strikes[int(np.argmin(np.abs(common_strikes - fwd)))])
        f_row = front_df[front_df["strike"] == k_atm].iloc[0]
        b_row = back_df[back_df["strike"] == k_atm].iloc[0]

        net_debit = float(b_row["best_offer"] - f_row["best_bid"])
        if net_debit <= 0.0:
            return None, "non_positive_debit"
        mult = int(f_row["contract_size"])
        cap = net_debit * mult
        legs = [
            SelectedLegCandidate(f_row, -1, "front"),
            SelectedLegCandidate(b_row, +1, "back"),
        ]
        return (
            _build_proposal(
                legs=legs,
                capital_per_unit=cap,
                collateral_per_unit=0.0,
                max_loss_per_unit=cap,
                max_profit_per_unit=None,  # path- & back-IV dependent
            ),
            "ok",
        )


class IronCondorStrategy(OptionStrategy):
    """Short OTM put spread + short OTM call spread (same expiry & settlement)."""

    def __init__(
        self,
        am_settlement: Literal[0, 1],
        short_put_delta: float = 0.20,
        long_put_delta: float = 0.08,
        short_call_delta: float = 0.20,
        long_call_delta: float = 0.08,
        wing_width_pct: Optional[float] = None,
        wing_width_pts: Optional[float] = None,
        name: Optional[str] = None,
        entry: Optional[EntryRules] = None,
        selection: Optional[ContractSelectionRules] = None,
        exit: Optional[ExitRules] = None,
        sizing: Optional[SizingRules] = None,
        initial_capital: float = 1_000_000.0,
        fee_per_contract: float = 0.0,
    ) -> None:
        self.short_put_delta = float(short_put_delta)
        self.long_put_delta = float(long_put_delta)
        self.short_call_delta = float(short_call_delta)
        self.long_call_delta = float(long_call_delta)
        self.wing_width_pct = wing_width_pct
        self.wing_width_pts = wing_width_pts

        sl = settlement_label(am_settlement)
        spec = StrategySpec(
            name=name or f"iron_condor_{sl}",
            strategy_type="iron_condor",
            am_settlement=am_settlement,
            description=(
                f"Short {int(short_put_delta*100)}d/{int(long_put_delta*100)}d put spread + "
                f"short {int(short_call_delta*100)}d/{int(long_call_delta*100)}d call spread."
            ),
            entry=entry or EntryRules(frequency="monthly", max_concurrent_positions=1),
            selection=selection
            or ContractSelectionRules(target_dte=30, min_dte=21, max_dte=45, max_rel_spread=1.0),
            exit=exit
            or ExitRules(
                profit_target_pct=0.50,
                profit_target_basis="credit",
                stop_loss_pct=2.00,
                stop_loss_basis="credit",
                min_dte=7,
            ),
            sizing=sizing or SizingRules(mode="fixed_contracts", fixed_contracts=1),
            capital=CapitalRules(
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
                capital_formula=(
                    "(max(put_width, call_width) - net_credit) * 100 * qty "
                    "[Reg-T collateral=max(put_width, call_width)*100*qty]"
                ),
                expiration_rule=_expiration_doc(am_settlement),
            ),
            extra_params={
                "short_put_delta": self.short_put_delta,
                "long_put_delta": self.long_put_delta,
                "short_call_delta": self.short_call_delta,
                "long_call_delta": self.long_call_delta,
                "wing_width_pct": self.wing_width_pct,
                "wing_width_pts": self.wing_width_pts,
            },
        )
        super().__init__(spec)

    def select_trade(
        self,
        date: pd.Timestamp,
        chain_df: pd.DataFrame,
        daily_row: pd.Series,
    ) -> tuple[Optional[TradeProposal], str]:
        elig = _filter_tradable_quotes(chain_df, self.spec.selection)
        exdate = _pick_expiry(
            elig,
            self.spec.selection.min_dte,
            self.spec.selection.max_dte,
            self.spec.selection.target_dte,
        )
        if exdate is None:
            return None, "no_expiry_in_window"

        slc = elig[elig["exdate"] == exdate]
        fwd = _reference_forward(slc, daily_row)

        sp = _pick_by_delta(slc, "P", self.short_put_delta, max_strike=fwd)
        sc = _pick_by_delta(slc, "C", self.short_call_delta, min_strike=fwd)
        if sp is None or sc is None:
            return None, "missing_short_wings"

        if self.wing_width_pts is not None:
            lp = _pick_strike_near(
                slc, "P", float(sp["strike"]) - self.wing_width_pts,
                max_strike=float(sp["strike"]),
            )
            lc = _pick_strike_near(
                slc, "C", float(sc["strike"]) + self.wing_width_pts,
                min_strike=float(sc["strike"]),
            )
        elif self.wing_width_pct is not None:
            lp = _pick_strike_near(
                slc, "P", float(sp["strike"]) - self.wing_width_pct * fwd,
                max_strike=float(sp["strike"]),
            )
            lc = _pick_strike_near(
                slc, "C", float(sc["strike"]) + self.wing_width_pct * fwd,
                min_strike=float(sc["strike"]),
            )
        else:
            lp = _pick_by_delta(slc, "P", self.long_put_delta, max_strike=float(sp["strike"]))
            lc = _pick_by_delta(slc, "C", self.long_call_delta, min_strike=float(sc["strike"]))

        if lp is None or lc is None:
            return None, "missing_long_wings"
        if not (float(lp["strike"]) < float(sp["strike"]) < float(sc["strike"]) < float(lc["strike"])):
            return None, "invalid_condor_strike_order"

        net_credit = float(
            sp["best_bid"] + sc["best_bid"] - lp["best_offer"] - lc["best_offer"]
        )
        if net_credit <= 0.0:
            return None, "non_positive_credit"

        mult = int(sp["contract_size"])
        put_width = (float(sp["strike"]) - float(lp["strike"])) * mult
        call_width = (float(lc["strike"]) - float(sc["strike"])) * mult
        max_width = max(put_width, call_width)
        credit_dollars = net_credit * mult
        if credit_dollars >= max_width:
            return None, "inverted_credit_ge_width"

        max_loss = max_width - credit_dollars
        legs = [
            SelectedLegCandidate(lp, +1, "long_put"),
            SelectedLegCandidate(sp, -1, "short_put"),
            SelectedLegCandidate(sc, -1, "short_call"),
            SelectedLegCandidate(lc, +1, "long_call"),
        ]
        return (
            _build_proposal(
                legs=legs,
                capital_per_unit=max_loss,
                collateral_per_unit=max_width,
                max_loss_per_unit=max_loss,
                max_profit_per_unit=credit_dollars,
            ),
            "ok",
        )
