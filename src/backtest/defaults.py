"""Default Phase 10 core strategy suite (strictly separated AM vs PM)."""

from __future__ import annotations

import pandas as pd

from src.backtest.models import ContractSelectionRules, EntryRules, ExitRules, SizingRules
from src.backtest.strategies import (
    CalendarSpreadStrategy,
    IronCondorStrategy,
    LongStraddleStrategy,
    OptionStrategy,
    VerticalSpreadStrategy,
)


def build_core_strategy_suite(
    initial_capital: float = 1_000_000.0,
    fee_per_contract: float = 0.0,
) -> list[OptionStrategy]:
    """Construct the baseline Phase 10 suite across both AM (NDX) and PM (NDXP).

    Includes:
    - Long straddle (30d ATM call + put)
    - Bull put credit vertical (30d -30d/-15d put spread)
    - Bull call debit vertical (30d +50d/+25d call spread)
    - Call calendar spread (short ~30d ATM / long ~60d ATM call)
    - Iron condor (30d -20d/-8d put spread + +20d/+8d call spread)

    All strategies use fixed 1-contract sizing by default so per-contract
    capital, PnL, and bid-ask execution drag are directly comparable without
    compounding distortions.
    """
    strategies: list[OptionStrategy] = []
    for am in (0, 1):
        entry = EntryRules(frequency="monthly", max_concurrent_positions=1)
        sizing = SizingRules(mode="fixed_contracts", fixed_contracts=1)

        strategies.append(
            LongStraddleStrategy(
                am_settlement=am,
                entry=entry,
                selection=ContractSelectionRules(
                    target_dte=30, min_dte=21, max_dte=45, max_rel_spread=1.0
                ),
                exit=ExitRules(
                    profit_target_pct=0.50,
                    profit_target_basis="debit",
                    stop_loss_pct=0.40,
                    stop_loss_basis="debit",
                    min_dte=7,
                ),
                sizing=sizing,
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
            )
        )
        strategies.append(
            VerticalSpreadStrategy(
                am_settlement=am,
                variant="bull_put_credit",
                entry=entry,
                selection=ContractSelectionRules(
                    target_dte=30, min_dte=21, max_dte=45, cp_flag="P", max_rel_spread=1.0
                ),
                sizing=sizing,
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
            )
        )
        strategies.append(
            VerticalSpreadStrategy(
                am_settlement=am,
                variant="bull_call_debit",
                entry=entry,
                selection=ContractSelectionRules(
                    target_dte=30, min_dte=21, max_dte=45, cp_flag="C", max_rel_spread=1.0
                ),
                sizing=sizing,
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
            )
        )
        strategies.append(
            CalendarSpreadStrategy(
                am_settlement=am,
                cp_flag="C",
                entry=entry,
                sizing=sizing,
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
            )
        )
        strategies.append(
            IronCondorStrategy(
                am_settlement=am,
                short_put_delta=0.20,
                long_put_delta=0.08,
                short_call_delta=0.20,
                long_call_delta=0.08,
                entry=entry,
                sizing=sizing,
                initial_capital=initial_capital,
                fee_per_contract=fee_per_contract,
            )
        )
    return strategies


def strategy_spec_table(strategies: list[OptionStrategy]) -> pd.DataFrame:
    """Return an inspectable DataFrame covering all 6 Phase 10 specification areas."""
    return pd.DataFrame([s.spec.to_summary_dict() for s in strategies])
