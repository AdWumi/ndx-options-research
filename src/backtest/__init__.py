"""Phase 10 reusable NDX options backtesting framework."""

from src.backtest.defaults import build_core_strategy_suite, strategy_spec_table
from src.backtest.engine import BacktestEngine
from src.backtest.models import (
    BacktestResult,
    CapitalRules,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    OptionLeg,
    Position,
    SizingRules,
    SkippedSignal,
    StrategySpec,
    settlement_label,
)
from src.backtest.strategies import (
    CalendarSpreadStrategy,
    IronCondorStrategy,
    LongStraddleStrategy,
    OptionStrategy,
    VerticalSpreadStrategy,
)

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "CalendarSpreadStrategy",
    "CapitalRules",
    "ContractSelectionRules",
    "EntryRules",
    "ExitRules",
    "IronCondorStrategy",
    "LongStraddleStrategy",
    "OptionLeg",
    "OptionStrategy",
    "Position",
    "SizingRules",
    "SkippedSignal",
    "StrategySpec",
    "VerticalSpreadStrategy",
    "build_core_strategy_suite",
    "settlement_label",
    "strategy_spec_table",
]
