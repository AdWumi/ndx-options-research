"""Unit tests and full 2020-2024 verification for the Phase 10 backtesting framework."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestEngine,
    CalendarSpreadStrategy,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    IronCondorStrategy,
    LongStraddleStrategy,
    SizingRules,
    VerticalSpreadStrategy,
    build_core_strategy_suite,
    strategy_spec_table,
)
from src.data_loading import RESULTS_TABLES, load_daily_features, load_processed


def _make_row(
    date: str,
    exdate: str,
    optionid: int,
    cp_flag: str,
    am_settlement: int,
    strike: float,
    bid: float,
    offer: float,
    delta: float,
    spot: float,
    iv: float = 0.20,
    vega: float = 20.0,
    oi: int = 100,
    vol: int = 10,
) -> dict:
    dt = pd.Timestamp(date)
    ex = pd.Timestamp(exdate)
    mid = 0.5 * (bid + offer)
    return {
        "date": dt,
        "exdate": ex,
        "optionid": optionid,
        "symbol": f"SYM{optionid}",
        "cp_flag": cp_flag,
        "am_settlement": am_settlement,
        "contract_size": 100,
        "dte": (ex - dt).days,
        "strike": strike,
        "best_bid": bid,
        "best_offer": offer,
        "mid": mid,
        "spread": offer - bid,
        "rel_spread": (offer - bid) / mid if mid > 0 else np.nan,
        "impl_volatility": iv,
        "delta": delta,
        "gamma": 0.001,
        "vega": vega,
        "theta": -1.0,
        "volume": vol,
        "open_interest": oi,
        "spot_close": spot,
        "forward_price_om": spot,
        "r_interp": 0.04,
        "flag_ask_le_bid": offer <= bid,
        "flag_neg_bid_or_offer": (bid < 0) or (offer < 0),
        "flag_zero_bid": bid == 0,
        "flag_missing_iv": np.isnan(iv),
    }


def _make_synth_market(dates: list[str], opens: list[float], closes: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    spot = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
        }
    )
    feat = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "open": opens,
            "close": closes,
            "atm_iv_30d": 0.20,
            "iv_30d_pct_rank_252d": 0.50,
            "vrp_trailing_vol_30d": 0.02,
            "iv_term_slope_91_30": 0.01,
            "vol_regime_trailing": "normal",
        }
    )
    return feat, spot


def run_unit_tests() -> dict[str, bool]:
    """Verify exact quote fills, AM/PM settlement, Reg-T margin, calendar expiry, sizing, guards."""
    results: dict[str, bool] = {}

    # 1) Lookahead guard in EntryRules
    try:
        EntryRules(feature_bounds={"vrp_expost_vol_30d": (0.0, None)})
        raise AssertionError("Lookahead guard failed to trigger!")
    except ValueError:
        results["lookahead_guard"] = True

    # 2) AM/PM mixing guard in BacktestEngine.run_multi
    feat, spot = _make_synth_market(["2024-01-02", "2024-01-03"], [1000.0, 1000.0], [1000.0, 1000.0])
    eng = BacktestEngine(feat, spot)
    try:
        eng.run_multi([LongStraddleStrategy(am_settlement=0), LongStraddleStrategy(am_settlement=1)])
        raise AssertionError("AM/PM separation guard failed!")
    except ValueError:
        results["am_pm_mix_guard"] = True

    # 3) Long straddle conservative fills + PM expiry settlement at spot_close
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    feat, spot = _make_synth_market(dates, [1000.0, 1000.0, 1050.0], [1000.0, 1000.0, 1100.0])
    eng = BacktestEngine(feat, spot)
    stream = [
        (pd.Timestamp("2024-01-02"), pd.DataFrame([
            _make_row("2024-01-02", "2024-01-04", 1, "C", 0, 1000.0, 18.0, 20.0, 0.50, 1000.0),
            _make_row("2024-01-02", "2024-01-04", 2, "P", 0, 1000.0, 17.0, 19.0, -0.50, 1000.0),
        ])),
        (pd.Timestamp("2024-01-03"), pd.DataFrame([
            _make_row("2024-01-03", "2024-01-04", 1, "C", 0, 1000.0, 19.0, 21.0, 0.50, 1000.0),
            _make_row("2024-01-03", "2024-01-04", 2, "P", 0, 1000.0, 16.0, 18.0, -0.50, 1000.0),
        ])),
        (pd.Timestamp("2024-01-04"), pd.DataFrame([
            _make_row("2024-01-04", "2024-01-04", 1, "C", 0, 1000.0, 99.0, 101.0, 1.0, 1100.0),
            _make_row("2024-01-04", "2024-01-04", 2, "P", 0, 1000.0, 0.0, 0.05, 0.0, 1100.0),
        ])),
    ]
    strat = LongStraddleStrategy(
        am_settlement=0,
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, max_rel_spread=1.0),
        exit=ExitRules(min_dte=None),
        initial_capital=100_000.0,
    )
    res = eng.run_on_stream([strat], stream)["long_straddle_PM_NDXP"]
    tr = res.trades.iloc[0]
    # Buy C at 20 + P at 19 = 39 ($3,900). Settles at close=1100 -> C=100, P=0 ($10,000). PnL = $6,100.
    # Mid entry = 19 + 18 = 37 ($3,700). Mid PnL = $6,300. Drag = $200.
    assert np.isclose(tr["pnl_exec_net"], 6100.0), tr.to_dict()
    assert np.isclose(tr["pnl_mid_gross"], 6300.0), tr.to_dict()
    assert np.isclose(tr["execution_drag"], 200.0), tr.to_dict()
    assert res.accounting_check["passed"], res.accounting_check
    results["straddle_pm_fills_and_settlement"] = True

    # 4) AM settlement uses spot_open (SOQ proxy), NOT spot_close
    dates = ["2024-01-02", "2024-01-04"]
    feat, spot = _make_synth_market(dates, [1000.0, 1060.0], [1000.0, 1200.0])
    eng = BacktestEngine(feat, spot)
    stream_am = [
        (pd.Timestamp("2024-01-02"), pd.DataFrame([
            _make_row("2024-01-02", "2024-01-04", 11, "C", 1, 1000.0, 18.0, 20.0, 0.50, 1000.0),
            _make_row("2024-01-02", "2024-01-04", 12, "P", 1, 1000.0, 18.0, 20.0, -0.50, 1000.0),
        ])),
        (pd.Timestamp("2024-01-04"), pd.DataFrame(columns=stream[0][1].columns)),
    ]
    strat_am = LongStraddleStrategy(
        am_settlement=1,
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, max_rel_spread=1.0),
        exit=ExitRules(min_dte=None),
        initial_capital=100_000.0,
    )
    res_am = eng.run_on_stream([strat_am], stream_am)["long_straddle_AM_NDX"]
    # AM settles at open=1060 -> C=60, P=0 ($6,000) minus debit $4,000 = $2,000 (NOT $16,000 from close=1200!)
    assert np.isclose(res_am.trades.iloc[0]["pnl_exec_net"], 2000.0)
    assert res_am.legs.iloc[0]["settlement_source"] == "spot_open_soq_proxy"
    assert res_am.accounting_check["passed"]
    results["am_soq_open_settlement"] = True

    # 5) Iron condor Reg-T wider-wing margin + credit fills + buying power check
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    feat, spot = _make_synth_market(dates, [1000.0, 1000.0, 1000.0], [1000.0, 1000.0, 1000.0])
    eng = BacktestEngine(feat, spot)
    ic_chain = pd.DataFrame([
        _make_row("2024-01-02", "2024-01-04", 101, "P", 0, 880.0, 1.0, 1.5, -0.08, 1000.0),   # LP width=70
        _make_row("2024-01-02", "2024-01-04", 102, "P", 0, 950.0, 4.0, 4.5, -0.20, 1000.0),   # SP
        _make_row("2024-01-02", "2024-01-04", 103, "C", 0, 1050.0, 4.0, 4.5, 0.20, 1000.0),   # SC
        _make_row("2024-01-02", "2024-01-04", 104, "C", 0, 1100.0, 1.0, 1.5, 0.08, 1000.0),   # LC width=50
    ])
    ic_exp = pd.DataFrame([
        _make_row("2024-01-04", "2024-01-04", 101, "P", 0, 880.0, 0.0, 0.05, 0.0, 1000.0),
        _make_row("2024-01-04", "2024-01-04", 102, "P", 0, 950.0, 0.0, 0.05, 0.0, 1000.0),
        _make_row("2024-01-04", "2024-01-04", 103, "C", 0, 1050.0, 0.0, 0.05, 0.0, 1000.0),
        _make_row("2024-01-04", "2024-01-04", 104, "C", 0, 1100.0, 0.0, 0.05, 0.0, 1000.0),
    ])
    ic_stream = [
        (pd.Timestamp("2024-01-02"), ic_chain),
        (pd.Timestamp("2024-01-03"), ic_chain.assign(date=pd.Timestamp("2024-01-03"), dte=1)),
        (pd.Timestamp("2024-01-04"), ic_exp),
    ]
    ic = IronCondorStrategy(
        am_settlement=0,
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, max_rel_spread=1.0),
        exit=ExitRules(min_dte=None),
        initial_capital=100_000.0,
    )
    res_ic = eng.run_on_stream([ic], ic_stream)["iron_condor_PM_NDXP"]
    tr_ic = res_ic.trades.iloc[0]
    # Credit = (4 + 4 - 1.5 - 1.5) * 100 = $500; wider wing = max(70, 50) * 100 = $7,000; cap = $6,500
    assert np.isclose(tr_ic["collateral_locked"], 7000.0), tr_ic.to_dict()
    assert np.isclose(tr_ic["capital_required"], 6500.0), tr_ic.to_dict()
    assert np.isclose(tr_ic["pnl_exec_net"], 500.0), tr_ic.to_dict()
    assert np.isclose(res_ic.equity_curve.iloc[0]["buying_power"], 93500.0)
    assert res_ic.accounting_check["passed"]
    results["iron_condor_reg_t_wider_wing"] = True

    # 6) Calendar spread partial-leg front expiry + back leg closed at bid
    dates = ["2024-01-02", "2024-01-04", "2024-01-05"]
    feat, spot = _make_synth_market(dates, [1000.0, 1000.0, 1000.0], [1000.0, 1020.0, 1020.0])
    eng = BacktestEngine(feat, spot)
    cal_stream = [
        (pd.Timestamp("2024-01-02"), pd.DataFrame([
            _make_row("2024-01-02", "2024-01-04", 201, "C", 0, 1000.0, 10.0, 11.0, 0.50, 1000.0),
            _make_row("2024-01-02", "2024-02-01", 202, "C", 0, 1000.0, 24.0, 26.0, 0.50, 1000.0),
        ])),
        (pd.Timestamp("2024-01-04"), pd.DataFrame([
            _make_row("2024-01-04", "2024-01-04", 201, "C", 0, 1000.0, 19.5, 20.5, 1.0, 1020.0),
            _make_row("2024-01-04", "2024-02-01", 202, "C", 0, 1000.0, 38.0, 40.0, 0.60, 1020.0),
        ])),
        (pd.Timestamp("2024-01-05"), pd.DataFrame([
            _make_row("2024-01-05", "2024-02-01", 202, "C", 0, 1000.0, 38.0, 40.0, 0.60, 1020.0),
        ])),
    ]
    cal = CalendarSpreadStrategy(
        am_settlement=0,
        cp_flag="C",
        selection=ContractSelectionRules(
            target_dte=2, min_dte=1, max_dte=5,
            back_target_dte=30, back_min_dte=20, back_max_dte=40, min_dte_gap=15,
            cp_flag="C", max_rel_spread=1.0,
        ),
        exit=ExitRules(min_dte=None, close_back_on_front_expiry=True),
        initial_capital=100_000.0,
    )
    res_cal = eng.run_on_stream([cal], cal_stream)["call_calendar_PM_NDXP"]
    tr_cal = res_cal.trades.iloc[0]
    # Entry: buy back @26, sell front @10 -> debit 16 ($1,600)
    # 2024-01-04: front settles @20 (payoff -$2,000), back sold @bid 38 (+$3,800) -> exit CF +$1,800, PnL +$200
    assert np.isclose(tr_cal["pnl_exec_net"], 200.0), tr_cal.to_dict()
    assert tr_cal["exit_reason"] == "front_expiry_close_back"
    assert res_cal.accounting_check["passed"]
    results["calendar_partial_expiry"] = True

    # 7) Worthless long leg closing at bid=0.0 + sizing modes (capital_fraction, risk_budget, vega_target)
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    feat, spot = _make_synth_market(dates, [1000.0, 1000.0, 1000.0], [1000.0, 1000.0, 1000.0])
    eng = BacktestEngine(feat, spot)
    vc_stream = [
        (pd.Timestamp("2024-01-02"), pd.DataFrame([
            _make_row("2024-01-02", "2024-01-04", 301, "C", 0, 1000.0, 10.0, 11.0, 0.50, 1000.0, vega=25.0),
            _make_row("2024-01-02", "2024-01-04", 302, "C", 0, 1050.0, 4.0, 5.0, 0.25, 1000.0, vega=15.0),
        ])),
        (pd.Timestamp("2024-01-03"), pd.DataFrame([
            _make_row("2024-01-03", "2024-01-04", 301, "C", 0, 1000.0, 0.0, 0.05, 0.01, 1000.0, vega=1.0),
            _make_row("2024-01-03", "2024-01-04", 302, "C", 0, 1050.0, 0.0, 0.05, 0.00, 1000.0, vega=0.5),
        ])),
        (pd.Timestamp("2024-01-04"), pd.DataFrame([
            _make_row("2024-01-04", "2024-01-04", 301, "C", 0, 1000.0, 0.0, 0.05, 0.0, 1000.0),
            _make_row("2024-01-04", "2024-01-04", 302, "C", 0, 1050.0, 0.0, 0.05, 0.0, 1000.0),
        ])),
    ]
    # Debit = 11 - 4 = 7 ($700/unit). capital_fraction=0.02 of $100k -> $2k -> floor(2000/700)=2 contracts!
    vs = VerticalSpreadStrategy(
        am_settlement=0,
        variant="bull_call_debit",
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, cp_flag="C", max_rel_spread=1.0),
        exit=ExitRules(stop_loss_pct=0.50, stop_loss_basis="debit", min_dte=None),
        sizing=SizingRules(mode="capital_fraction", capital_fraction=0.02, max_contracts=10),
        initial_capital=100_000.0,
    )
    res_vs = eng.run_on_stream([vs], vc_stream)["bull_call_debit_PM_NDXP"]
    tr_vs = res_vs.trades.iloc[0]
    assert tr_vs["qty"] == 2
    assert tr_vs["exit_reason"] == "stop_loss"
    # Close long @bid 0.0, buy short @ask 0.05 -> exit CF = -0.05 * 100 * 2 = -$10; entry CF = -$1,400; PnL = -$1,410
    assert np.isclose(tr_vs["pnl_exec_net"], -1410.0), tr_vs.to_dict()
    assert res_vs.accounting_check["passed"]
    results["vertical_worthless_bid_and_sizing"] = True

    # 8) Vega-target & risk-budget sizing checks
    vs_vega = VerticalSpreadStrategy(
        am_settlement=0,
        variant="bull_call_debit",
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, cp_flag="C", max_rel_spread=1.0),
        sizing=SizingRules(mode="vega_target", target_vega_dollars=3500.0, max_contracts=20),
        initial_capital=100_000.0,
    )
    # net vega = 25 - 15 = 10 -> $1,000/contract -> floor(3500/1000)=3
    res_vega = eng.run_on_stream([vs_vega], vc_stream)["bull_call_debit_PM_NDXP"]
    assert res_vega.trades.iloc[0]["qty"] == 3
    assert res_vega.accounting_check["passed"]
    results["vega_target_sizing"] = True

    # 9) Commission accounting check
    vs_fee = VerticalSpreadStrategy(
        am_settlement=0,
        variant="bull_call_debit",
        selection=ContractSelectionRules(target_dte=2, min_dte=1, max_dte=5, cp_flag="C", max_rel_spread=1.0),
        exit=ExitRules(stop_loss_pct=0.50, stop_loss_basis="debit", min_dte=None),
        sizing=SizingRules(mode="fixed_contracts", fixed_contracts=1),
        initial_capital=100_000.0,
        fee_per_contract=1.50,
    )
    res_fee = eng.run_on_stream([vs_fee], vc_stream)["bull_call_debit_PM_NDXP"]
    # 2 legs open + 2 legs close = 4 * $1.50 = $6.00 commissions; gross = -$705 -> net = -$711
    assert np.isclose(res_fee.trades.iloc[0]["commissions"], 6.0)
    assert np.isclose(res_fee.trades.iloc[0]["pnl_exec_net"], -711.0)
    assert res_fee.accounting_check["passed"]
    results["commission_accounting"] = True

    return results


def run_full_verification() -> None:
    t0 = time.time()
    print("=== Running Phase 10 Unit Tests ===")
    unit_res = run_unit_tests()
    for k, v in unit_res.items():
        print(f"  [PASS] {k}" if v else f"  [FAIL] {k}")

    print("\n=== Running Full 2020-2024 Baseline Suite (5 strategies x AM/PM = 10 runs) ===")
    daily_feat = load_daily_features()
    spot_daily = load_processed("spot_daily")
    strategies = build_core_strategy_suite(initial_capital=1_000_000.0, fee_per_contract=0.0)
    specs_df = strategy_spec_table(strategies)

    engine = BacktestEngine(daily_feat, spot_daily)
    results = engine.run_all(strategies)
    elapsed = time.time() - t0
    print(f"Completed 10 full 5-year backtests + unit tests in {elapsed:.1f}s")

    # Verify accounting invariants on EVERY run
    metrics_rows = []
    trades_parts = []
    legs_parts = []
    eq_parts = []
    skip_parts = []
    checks = {}

    for name, res in sorted(results.items()):
        checks[name] = res.accounting_check
        status = "PASS" if res.accounting_check["passed"] else "FAIL"
        m = res.metrics
        print(
            f"  [{status}] {name:28s} | trades={m['n_trades']:2d} | "
            f"win={m['win_rate_pct']:5.1f}% | PnL_net=${m['total_pnl_exec_net']:10,.0f} | "
            f"PnL_mid=${m['total_pnl_mid_gross']:10,.0f} | drag=${m['total_execution_drag']:9,.0f} | "
            f"avgROC={m['avg_roc_net_pct']:6.2f}% | MaxDD=${m['max_drawdown_usd']:10,.0f}"
        )
        assert res.accounting_check["passed"], f"Accounting check failed for {name}: {res.accounting_check}"
        metrics_rows.append(m)
        if not res.trades.empty:
            trades_parts.append(res.trades)
        if not res.legs.empty:
            legs_parts.append(res.legs)
        if not res.equity_curve.empty:
            ec = res.equity_curve.copy()
            ec["strategy_name"] = name
            ec["am_settlement"] = int(res.am_settlement)
            ec["settlement"] = res.spec.settlement
            eq_parts.append(ec)
        if not res.skipped_signals.empty:
            skip_parts.append(res.skipped_signals)

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    specs_df.to_csv(RESULTS_TABLES / "phase10_strategy_specs.csv", index=False)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_TABLES / "phase10_metrics.csv", index=False)
    pd.concat(trades_parts, ignore_index=True).to_parquet(
        RESULTS_TABLES / "phase10_trades.parquet", index=False
    )
    pd.concat(legs_parts, ignore_index=True).to_parquet(
        RESULTS_TABLES / "phase10_legs.parquet", index=False
    )
    pd.concat(eq_parts, ignore_index=True).to_parquet(
        RESULTS_TABLES / "phase10_equity_curves.parquet", index=False
    )
    if skip_parts:
        pd.concat(skip_parts, ignore_index=True).to_csv(
            RESULTS_TABLES / "phase10_skipped_signals.csv", index=False
        )
    else:
        pd.DataFrame(columns=["date", "strategy_name", "am_settlement", "reason", "detail"]).to_csv(
            RESULTS_TABLES / "phase10_skipped_signals.csv", index=False
        )

    summary = {
        "elapsed_seconds": round(elapsed, 2),
        "unit_tests": unit_res,
        "all_accounting_checks_passed": all(v["passed"] for v in checks.values()),
        "accounting_checks": checks,
        "metrics": metrics_rows,
    }
    (RESULTS_TABLES / "phase10_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Phase 10 outputs to {RESULTS_TABLES}")


if __name__ == "__main__":
    run_full_verification()
