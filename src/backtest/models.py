"""Structured data models for the Phase 10 NDX options backtesting framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import pandas as pd

SettlementCode = Literal[0, 1]
SizingMode = Literal["fixed_contracts", "capital_fraction", "risk_budget", "vega_target"]
EntryFrequency = Literal["daily", "weekly", "biweekly", "monthly"]

SIDE_TO_SIGN = {
    "long": 1,
    "buy": 1,
    "short": -1,
    "sell": -1,
}


def settlement_label(am_settlement: int) -> str:
    """Return canonical label distinguishing AM (NDX) vs PM (NDXP)."""
    if am_settlement == 1:
        return "AM_NDX"
    if am_settlement == 0:
        return "PM_NDXP"
    raise ValueError(f"am_settlement must be 0 or 1, got {am_settlement!r}")


@dataclass(frozen=True)
class EntryRules:
    """Zero-lookahead entry timing and feature filter rules."""

    frequency: EntryFrequency = "monthly"
    rebalance_weekday: Optional[int] = None  # 0=Mon..4=Fri (used for weekly/biweekly)
    min_days_between_entries: int = 1
    max_concurrent_positions: int = 1
    allowed_vol_regimes: Optional[tuple[str, ...]] = None  # uses vol_regime_trailing
    min_iv_30d: Optional[float] = None
    max_iv_30d: Optional[float] = None
    min_iv_pct_rank: Optional[float] = None  # trailing 252d rank [0, 1]
    max_iv_pct_rank: Optional[float] = None
    min_vrp_trailing: Optional[float] = None  # atm_iv_30d - rv_cc_21d
    max_vrp_trailing: Optional[float] = None
    min_term_slope_91_30: Optional[float] = None  # atm_iv_91d - atm_iv_30d
    max_term_slope_91_30: Optional[float] = None
    feature_bounds: dict[str, tuple[Optional[float], Optional[float]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        # Hard guard against accidental lookahead columns in custom feature_bounds.
        for col in self.feature_bounds:
            low = col.lower()
            if "expost" in low or "fwd" in low or "forward_ret" in low:
                raise ValueError(
                    f"Lookahead column {col!r} is forbidden in EntryRules.feature_bounds."
                )


@dataclass(frozen=True)
class ContractSelectionRules:
    """Contract selection and entry-quote liquidity constraints."""

    target_dte: int = 30
    min_dte: int = 21
    max_dte: int = 45
    back_target_dte: Optional[int] = None
    back_min_dte: Optional[int] = None
    back_max_dte: Optional[int] = None
    min_dte_gap: int = 20
    cp_flag: Literal["C", "P"] = "C"
    require_positive_bid: bool = True
    require_valid_spread: bool = True
    require_non_null_iv: bool = True
    min_open_interest: int = 0
    min_volume: int = 0
    max_rel_spread: Optional[float] = 1.0  # (offer - bid) / mid; None disables


@dataclass(frozen=True)
class ExitRules:
    """Exit thresholds evaluated on daily quotes prior to expiration."""

    profit_target_pct: Optional[float] = None
    stop_loss_pct: Optional[float] = None
    profit_target_basis: Literal["debit", "credit", "max_profit"] = "debit"
    stop_loss_basis: Literal["debit", "credit", "max_loss"] = "debit"
    min_dte: Optional[int] = 7
    max_holding_td: Optional[int] = None
    close_back_on_front_expiry: bool = True
    allow_stale_exit: bool = True


@dataclass(frozen=True)
class SizingRules:
    """Position sizing rules producing integer contract quantities."""

    mode: SizingMode = "fixed_contracts"
    fixed_contracts: int = 1
    capital_fraction: float = 0.10
    risk_pct: float = 0.02
    target_vega_dollars: float = 500.0
    max_contracts: int = 25


@dataclass(frozen=True)
class CapitalRules:
    """Capital and transaction-cost conventions."""

    initial_capital: float = 1_000_000.0
    fee_per_contract: float = 0.0  # optional per-leg exchange/broker fee ($/contract)
    margin_regime: Literal["reg_t_defined_risk"] = "reg_t_defined_risk"
    capital_formula: str = ""
    expiration_rule: str = ""


@dataclass(frozen=True)
class StrategySpec:
    """Complete, inspectable specification of all 6 Phase 10 strategy components."""

    name: str
    strategy_type: str
    am_settlement: SettlementCode
    description: str
    entry: EntryRules
    selection: ContractSelectionRules
    exit: ExitRules
    sizing: SizingRules
    capital: CapitalRules
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def settlement(self) -> str:
        return settlement_label(self.am_settlement)

    def to_summary_dict(self) -> dict[str, Any]:
        """Flatten all 6 strategy dimensions for tables and JSON serialization."""
        return {
            "name": self.name,
            "strategy_type": self.strategy_type,
            "settlement": self.settlement,
            "am_settlement": int(self.am_settlement),
            "entry_frequency": self.entry.frequency,
            "entry_max_concurrent": self.entry.max_concurrent_positions,
            "entry_iv_pct_rank": (self.entry.min_iv_pct_rank, self.entry.max_iv_pct_rank),
            "entry_vrp_trailing": (self.entry.min_vrp_trailing, self.entry.max_vrp_trailing),
            "entry_term_slope": (
                self.entry.min_term_slope_91_30,
                self.entry.max_term_slope_91_30,
            ),
            "entry_regimes": self.entry.allowed_vol_regimes,
            "target_dte": self.selection.target_dte,
            "dte_window": (self.selection.min_dte, self.selection.max_dte),
            "back_target_dte": self.selection.back_target_dte,
            "max_rel_spread": self.selection.max_rel_spread,
            "min_oi": self.selection.min_open_interest,
            "sizing_mode": self.sizing.mode,
            "fixed_contracts": self.sizing.fixed_contracts,
            "capital_fraction": self.sizing.capital_fraction,
            "profit_target": (
                f"{self.exit.profit_target_pct:.0%} of {self.exit.profit_target_basis}"
                if self.exit.profit_target_pct is not None
                else None
            ),
            "stop_loss": (
                f"{self.exit.stop_loss_pct:.0%} of {self.exit.stop_loss_basis}"
                if self.exit.stop_loss_pct is not None
                else None
            ),
            "min_exit_dte": self.exit.min_dte,
            "max_holding_td": self.exit.max_holding_td,
            "expiration_rule": self.capital.expiration_rule,
            "capital_formula": self.capital.capital_formula,
            "initial_capital": self.capital.initial_capital,
            "fee_per_contract": self.capital.fee_per_contract,
        }


@dataclass
class OptionLeg:
    """Single option leg belonging to a multi-leg position."""

    optionid: int
    symbol: str
    cp_flag: str
    am_settlement: int
    exdate: pd.Timestamp
    strike: float
    multiplier: int
    side_sign: int  # +1 long, -1 short
    role: str
    open_date: pd.Timestamp
    open_bid: float
    open_offer: float
    open_mid: float
    open_price: float  # ask for buy, bid for sell
    open_iv: float
    open_delta: float
    open_gamma: float
    open_vega: float
    open_theta: float
    # Dynamic mark state
    last_quote_date: pd.Timestamp = field(init=False)
    last_bid: float = field(init=False)
    last_offer: float = field(init=False)
    last_mid: float = field(init=False)
    last_iv: float = field(init=False)
    last_delta: float = field(init=False)
    last_gamma: float = field(init=False)
    last_vega: float = field(init=False)
    last_theta: float = field(init=False)
    last_dte: int = 0
    stale_mark_days: int = 0
    total_stale_mark_days: int = 0
    # Close state
    is_closed: bool = False
    close_date: Optional[pd.Timestamp] = None
    close_bid: Optional[float] = None
    close_offer: Optional[float] = None
    close_mid: Optional[float] = None
    close_price: Optional[float] = None
    close_reason: Optional[str] = None
    settlement_spot: Optional[float] = None
    settlement_source: Optional[str] = None
    in_the_money_at_expiry: Optional[bool] = None

    def __post_init__(self) -> None:
        self.last_quote_date = self.open_date
        self.last_bid = self.open_bid
        self.last_offer = self.open_offer
        self.last_mid = self.open_mid
        self.last_iv = self.open_iv
        self.last_delta = self.open_delta
        self.last_gamma = self.open_gamma
        self.last_vega = self.open_vega
        self.last_theta = self.open_theta


@dataclass
class Position:
    """Open or closed multi-leg options position."""

    position_id: int
    strategy_name: str
    strategy_type: str
    am_settlement: int
    qty: int
    legs: list[OptionLeg]
    entry_date: pd.Timestamp
    entry_dte_front: int
    entry_dte_back: int
    entry_spot: float
    entry_regime: str
    entry_iv_30d: float
    entry_vrp_trailing: float
    entry_term_slope_91_30: float
    capital_required: float  # total economic capital deployed (debit or max_loss)
    collateral_locked: float  # Reg-T margin held against cash (0 for debits; width for credits)
    max_loss: Optional[float]
    max_profit: Optional[float]
    entry_net_exec_per_unit: float  # positive=debit paid, negative=credit received
    entry_net_mid_per_unit: float  # positive=debit paid, negative=credit received
    entry_cash_flow: float  # signed $ cash flow at entry (excl. commission)
    entry_mid_value: float  # signed $ mid value of legs at entry (+ for debit, - for credit)
    entry_commissions: float
    entry_spread_cost: float  # $ half-spread slippage incurred at entry (>= 0)
    entry_delta: float
    entry_gamma: float
    entry_vega: float
    entry_theta: float
    # Lifecycle state
    holding_td: int = 0
    is_closed: bool = False
    exit_date: Optional[pd.Timestamp] = None
    exit_reason: Optional[str] = None
    exit_spot: Optional[float] = None
    exit_cash_flow: float = 0.0
    exit_mid_value: float = 0.0
    exit_commissions: float = 0.0
    exit_spread_cost: float = 0.0
    status: str = "open"

    @property
    def is_credit(self) -> bool:
        return self.entry_net_exec_per_unit < 0.0

    @property
    def initial_debit_dollars(self) -> float:
        return max(self.entry_cash_flow * -1.0, 0.0)

    @property
    def initial_credit_dollars(self) -> float:
        return max(self.entry_cash_flow, 0.0)

    def current_mid_value(self) -> float:
        """Mark-to-market mid value of still-open legs."""
        return float(
            sum(
                leg.side_sign * leg.last_mid * leg.multiplier * self.qty
                for leg in self.legs
                if not leg.is_closed
            )
        )

    def current_liq_value(self) -> float:
        """Conservative liquidation value of still-open legs (sell long at bid, buy short at ask)."""
        total = 0.0
        for leg in self.legs:
            if leg.is_closed:
                continue
            liq_px = leg.last_bid if leg.side_sign > 0 else leg.last_offer
            total += leg.side_sign * liq_px * leg.multiplier * self.qty
        return float(total)

    def total_unrealized_pnl_mid(self) -> float:
        """Total position PnL at current mid (including any already-settled leg cash flows)."""
        return (
            self.entry_cash_flow
            + self.exit_cash_flow
            + self.current_mid_value()
            - self.entry_commissions
            - self.exit_commissions
        )

    def total_unrealized_pnl_liq(self) -> float:
        """Conservative total position PnL if remaining legs are liquidated now."""
        return (
            self.entry_cash_flow
            + self.exit_cash_flow
            + self.current_liq_value()
            - self.entry_commissions
            - self.exit_commissions
        )

    def min_open_dte(self) -> int:
        open_dtes = [leg.last_dte for leg in self.legs if not leg.is_closed]
        return int(min(open_dtes)) if open_dtes else 0

    def to_trade_record(self) -> dict[str, Any]:
        """Convert closed position into flat trade-ledger record."""
        pnl_exec_gross = self.entry_cash_flow + self.exit_cash_flow
        total_comm = self.entry_commissions + self.exit_commissions
        pnl_exec_net = pnl_exec_gross - total_comm
        pnl_mid_gross = self.exit_mid_value - self.entry_mid_value
        exec_drag = pnl_mid_gross - pnl_exec_gross
        roc_net = (
            pnl_exec_net / self.capital_required
            if self.capital_required and self.capital_required > 0
            else float("nan")
        )
        return {
            "position_id": self.position_id,
            "strategy_name": self.strategy_name,
            "strategy_type": self.strategy_type,
            "am_settlement": int(self.am_settlement),
            "settlement": settlement_label(self.am_settlement),
            "qty": self.qty,
            "n_legs": len(self.legs),
            "entry_date": self.entry_date,
            "exit_date": self.exit_date,
            "holding_td": self.holding_td,
            "entry_dte_front": self.entry_dte_front,
            "entry_dte_back": self.entry_dte_back,
            "entry_spot": self.entry_spot,
            "exit_spot": self.exit_spot,
            "entry_regime": self.entry_regime,
            "entry_iv_30d": self.entry_iv_30d,
            "entry_vrp_trailing": self.entry_vrp_trailing,
            "entry_term_slope_91_30": self.entry_term_slope_91_30,
            "entry_net_exec_per_unit": self.entry_net_exec_per_unit,
            "entry_net_mid_per_unit": self.entry_net_mid_per_unit,
            "capital_required": self.capital_required,
            "collateral_locked": self.collateral_locked,
            "max_loss": float("nan") if self.max_loss is None else float(self.max_loss),
            "max_profit": float("nan") if self.max_profit is None else float(self.max_profit),
            "entry_cash_flow": self.entry_cash_flow,
            "exit_cash_flow": self.exit_cash_flow,
            "pnl_exec_gross": pnl_exec_gross,
            "commissions": total_comm,
            "pnl_exec_net": pnl_exec_net,
            "pnl_mid_gross": pnl_mid_gross,
            "execution_drag": exec_drag,
            "entry_spread_cost": self.entry_spread_cost,
            "exit_spread_cost": self.exit_spread_cost,
            "roc_net": roc_net,
            "entry_delta": self.entry_delta,
            "entry_gamma": self.entry_gamma,
            "entry_vega": self.entry_vega,
            "entry_theta": self.entry_theta,
            "max_stale_mark_days": max((l.total_stale_mark_days for l in self.legs), default=0),
            "exit_reason": self.exit_reason,
            "strikes": "/".join(f"{l.strike:g}{l.cp_flag}" for l in self.legs),
            "exdates": "/".join(l.exdate.strftime("%Y-%m-%d") for l in self.legs),
        }


@dataclass
class SkippedSignal:
    """Audit record whenever an eligible signal does not result in a trade."""

    date: pd.Timestamp
    strategy_name: str
    am_settlement: int
    reason: str
    detail: str = ""


@dataclass
class BacktestResult:
    """Complete output of a single-strategy backtest run."""

    strategy_name: str
    strategy_type: str
    am_settlement: int
    spec: StrategySpec
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    legs: pd.DataFrame
    skipped_signals: pd.DataFrame
    metrics: dict[str, Any]
    accounting_check: dict[str, Any]
