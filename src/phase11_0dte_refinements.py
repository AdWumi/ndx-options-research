"""Phase 11 — 0DTE (1DTE -> 0DTE PM_NDXP) refinements, gating, slippage & OOS audit.

Experiments (strictly zero-lookahead, strictly separating PM_NDXP vs AM_NDX):
A. Asymmetric delta structures across w=$100 and w=$300 (put credit deltas 10-30,
   asymmetric iron condors 20P/10C, 20P/15C, 15P/10C, 15P/15C, 20P/20C, bear call
   credit 10-20, and bull call debit 50C).
B. Calendar & trailing-feature conditioning (weekend vs weekday, day-of-week,
   trailing 252d vol regime, trailing VRP sign, term-structure slope, trailing SMA20/50
   trend filter, IV percentile rank).
C. Execution slippage sensitivity curve: alpha in {0%, 25%, 50%, 75%, 100%} of the
   EOD half-spread plus $1.00/contract/leg fee, and exact breakeven slippage alpha*.
D. In-sample (2020-2022) vs out-of-sample (2023-2024) stability & t-stats.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest import (
    BacktestEngine,
    ContractSelectionRules,
    EntryRules,
    ExitRules,
    SizingRules,
)
from src.data_loading import RESULTS_TABLES, load_daily_features, load_processed
from src.phase10_0dte_widths import (
    INITIAL_CAPITAL,
    NextDayIronCondor,
    NextDayVerticalSpread,
    _load_short_dte_stream,
)

FEE_PER_LEG = 1.00  # realistic NDX index exchange + broker fee ($/contract/leg, entry only at expiry)
ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)


def _tstat(x: pd.Series) -> tuple[float, float]:
    vals = x.dropna().to_numpy(dtype=float)
    if len(vals) < 5:
        return 0.0, 1.0
    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-12:
        return 0.0, 1.0
    t = float(np.mean(vals) / (sd / np.sqrt(len(vals))))
    p = float(2.0 * stats.t.sf(abs(t), df=len(vals) - 1))
    return t, p


def _summarize_trades(tr: pd.DataFrame, label: str, width_pts: int, n_legs: int) -> dict:
    n = len(tr)
    if n == 0:
        return {"strategy_name": label, "n_trades": 0}
    mid = tr["pnl_mid_gross"]
    drag = tr["execution_drag"]
    net = tr["pnl_exec_net"]
    fee_tot = n * n_legs * FEE_PER_LEG
    pnl_50 = mid - 0.50 * drag - n_legs * FEE_PER_LEG
    pnl_00_fee = mid - n_legs * FEE_PER_LEG
    pnl_100_fee = net - n_legs * FEE_PER_LEG

    t_mid, p_mid = _tstat(mid)
    t_50, p_50 = _tstat(pnl_50)
    t_100, p_100 = _tstat(net)

    drag_sum = float(drag.sum())
    mid_sum = float(mid.sum())
    alpha_be_nofee = mid_sum / drag_sum if drag_sum > 0 else np.nan
    alpha_be_fee = (mid_sum - fee_tot) / drag_sum if drag_sum > 0 else np.nan

    # Trade-level annualized Sharpe proxy (mean / std * sqrt(trades/yr))
    trades_per_yr = n / 5.0
    def _sr(s: pd.Series) -> float:
        sd = float(s.std(ddof=1))
        return float(s.mean() / sd * np.sqrt(trades_per_yr)) if sd > 1e-12 else 0.0

    # In-sample vs Out-of-sample
    is_tr = tr[tr["entry_date"].dt.year <= 2022]
    oos_tr = tr[tr["entry_date"].dt.year >= 2023]
    avg_cap = float(tr["capital_required"].mean())

    return {
        "strategy_name": label,
        "width_pts": int(width_pts),
        "n_legs": int(n_legs),
        "n_trades": int(n),
        "avg_cap_req": round(avg_cap, 1),
        "win_rate_net_pct": round(100.0 * float((net > 0).mean()), 2),
        "win_rate_mid_pct": round(100.0 * float((mid > 0).mean()), 2),
        "pnl_mid_sum": round(mid_sum, 2),
        "exec_drag_sum": round(drag_sum, 2),
        "pnl_50_fee1_sum": round(float(pnl_50.sum()), 2),
        "pnl_net_sum": round(float(net.sum()), 2),
        "pnl_net_fee1_sum": round(float(pnl_100_fee.sum()), 2),
        "avg_pnl_mid": round(float(mid.mean()), 2),
        "avg_pnl_50_fee1": round(float(pnl_50.mean()), 2),
        "avg_pnl_net": round(float(net.mean()), 2),
        "t_mid": round(t_mid, 2),
        "p_mid": round(p_mid, 4),
        "t_50_fee1": round(t_50, 2),
        "p_50_fee1": round(p_50, 4),
        "t_net": round(t_100, 2),
        "sharpe_mid": round(_sr(mid), 3),
        "sharpe_50_fee1": round(_sr(pnl_50), 3),
        "sharpe_net": round(_sr(net), 3),
        "breakeven_alpha_nofee": round(float(alpha_be_nofee), 3) if np.isfinite(alpha_be_nofee) else None,
        "breakeven_alpha_fee1": round(float(alpha_be_fee), 3) if np.isfinite(alpha_be_fee) else None,
        "is_20_22_mid": round(float(is_tr["pnl_mid_gross"].sum()), 2) if len(is_tr) else 0.0,
        "is_20_22_50_fee1": round(float((is_tr["pnl_mid_gross"] - 0.5 * is_tr["execution_drag"] - n_legs * FEE_PER_LEG).sum()), 2) if len(is_tr) else 0.0,
        "oos_23_24_mid": round(float(oos_tr["pnl_mid_gross"].sum()), 2) if len(oos_tr) else 0.0,
        "oos_23_24_50_fee1": round(float((oos_tr["pnl_mid_gross"] - 0.5 * oos_tr["execution_drag"] - n_legs * FEE_PER_LEG).sum()), 2) if len(oos_tr) else 0.0,
        "oos_23_24_net": round(float(oos_tr["pnl_exec_net"].sum()), 2) if len(oos_tr) else 0.0,
    }


def _compute_slippage_curve(tr: pd.DataFrame, label: str, n_legs: int, fee_per_leg: float = FEE_PER_LEG) -> list[dict]:
    rows = []
    n = len(tr)
    for alpha in ALPHAS:
        pnl_nofee = tr["pnl_mid_gross"] - alpha * tr["execution_drag"]
        pnl_fee = pnl_nofee - n_legs * fee_per_leg
        t_nf, p_nf = _tstat(pnl_nofee)
        t_f, p_f = _tstat(pnl_fee)
        sr_f = float(pnl_fee.mean() / pnl_fee.std(ddof=1) * np.sqrt(n / 5.0)) if pnl_fee.std(ddof=1) > 1e-12 else 0.0
        rows.append({
            "strategy_name": label,
            "alpha_half_spread": alpha,
            "n_trades": n,
            "pnl_sum_nofee": round(float(pnl_nofee.sum()), 2),
            "pnl_sum_fee1": round(float(pnl_fee.sum()), 2),
            "avg_pnl_fee1": round(float(pnl_fee.mean()), 2),
            "win_rate_fee1_pct": round(100.0 * float((pnl_fee > 0).mean()), 2),
            "t_fee1": round(t_f, 2),
            "p_fee1": round(p_f, 4),
            "sharpe_fee1": round(sr_f, 3),
        })
    return rows


def main() -> None:
    t0 = time.time()
    daily_feat = load_daily_features().sort_values("date").reset_index(drop=True)
    spot_daily = load_processed("spot_daily").sort_values("date").reset_index(drop=True)

    # Add strictly trailing SMA20 / SMA50 trend flags (zero lookahead!)
    daily_feat["sma_20"] = daily_feat["close"].rolling(20).mean()
    daily_feat["sma_50"] = daily_feat["close"].rolling(50).mean()
    daily_feat["above_sma20"] = daily_feat["close"] > daily_feat["sma_20"]
    daily_feat["above_sma50"] = daily_feat["close"] > daily_feat["sma_50"]
    daily_feat["ret_1d_prev"] = daily_feat["close"].pct_change()  # t-1 close return known at entry!

    trading_dates = [pd.Timestamp(d) for d in spot_daily["date"]]
    next_td_map = dict(zip(trading_dates[:-1], trading_dates[1:]))
    final_dt = trading_dates[-1]

    engine = BacktestEngine(daily_feat, spot_daily)
    entry_daily = EntryRules(frequency="daily", max_concurrent_positions=1)
    exit_exp = ExitRules(min_dte=None)
    sizing_1 = SizingRules(mode="fixed_contracts", fixed_contracts=1)

    sel_any = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4,
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )
    sel_p = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4, cp_flag="P",
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )
    sel_c = ContractSelectionRules(
        target_dte=1, min_dte=1, max_dte=4, cp_flag="C",
        require_positive_bid=True, require_valid_spread=True,
        require_non_null_iv=True, max_rel_spread=None,
    )

    specs = []  # (strategy_obj, width_pts, n_legs, group)
    for w in (100, 300):
        # Bull Put Credit delta sweep
        for pd_val in (0.10, 0.15, 0.20, 0.25, 0.30):
            specs.append((
                NextDayVerticalSpread(
                    next_td_map=next_td_map, am_settlement=0, variant="bull_put_credit",
                    short_delta=pd_val, wing_width_pts=float(w),
                    name=f"bpc_{int(pd_val*100)}d_w{w}",
                    entry=entry_daily, selection=sel_p, exit=exit_exp,
                    sizing=sizing_1, initial_capital=INITIAL_CAPITAL,
                ), w, 2, "bull_put_credit"
            ))
        # Asymmetric & symmetric Iron Condors
        for pd_val, cd_val in [(0.20, 0.20), (0.20, 0.15), (0.20, 0.10), (0.15, 0.15), (0.15, 0.10)]:
            specs.append((
                NextDayIronCondor(
                    next_td_map=next_td_map, am_settlement=0,
                    short_put_delta=pd_val, short_call_delta=cd_val, wing_width_pts=float(w),
                    name=f"ic_{int(pd_val*100)}p{int(cd_val*100)}c_w{w}",
                    entry=entry_daily, selection=sel_any, exit=exit_exp,
                    sizing=sizing_1, initial_capital=INITIAL_CAPITAL,
                ), w, 4, "iron_condor"
            ))
        # Bear Call Credit controls
        for cd_val in (0.10, 0.15, 0.20):
            specs.append((
                NextDayVerticalSpread(
                    next_td_map=next_td_map, am_settlement=0, variant="bear_call_credit",
                    short_delta=cd_val, wing_width_pts=float(w),
                    name=f"bcc_{int(cd_val*100)}d_w{w}",
                    entry=entry_daily, selection=sel_c, exit=exit_exp,
                    sizing=sizing_1, initial_capital=INITIAL_CAPITAL,
                ), w, 2, "bear_call_credit"
            ))
        # Going WITH the drift: Bull Call Debit (ATM 50d long call, +w short call)
        specs.append((
            NextDayVerticalSpread(
                next_td_map=next_td_map, am_settlement=0, variant="bull_call_debit",
                long_delta=0.50, wing_width_pts=float(w),
                name=f"bcd_50d_w{w}",
                entry=entry_daily, selection=sel_c, exit=exit_exp,
                sizing=sizing_1, initial_capital=INITIAL_CAPITAL,
            ), w, 2, "bull_call_debit"
        ))

    print(f"Running {len(specs)} PM_NDXP 1DTE->0DTE strategy configurations in single streaming pass...")
    results = engine.run_on_stream(
        [s for s, _, _, _ in specs],
        _load_short_dte_stream(0, trading_dates),
        final_date=final_dt,
    )

    # Experiment A & D: Structure table + IS/OOS
    struct_rows = []
    trades_parts = []
    slip_rows = []
    eq_parts = []
    for s, w, n_legs, grp in specs:
        r = results[s.name]
        assert r.accounting_check["passed"], f"Accounting fail on {s.name}"
        row = _summarize_trades(r.trades, s.name, w, n_legs)
        row["group"] = grp
        struct_rows.append(row)
        tdf = r.trades.copy()
        tdf["group"] = grp
        tdf["width_pts"] = w
        tdf["n_legs"] = n_legs
        trades_parts.append(tdf)
        slip_rows.extend(_compute_slippage_curve(tdf, s.name, n_legs))
        ec = r.equity_curve.copy()
        ec["strategy_name"] = s.name
        ec["group"] = grp
        ec["width_pts"] = w
        eq_parts.append(ec)

    struct_df = pd.DataFrame(struct_rows)
    trades_all = pd.concat(trades_parts, ignore_index=True)
    slip_df = pd.DataFrame(slip_rows)
    eq_all = pd.concat(eq_parts, ignore_index=True)

    # Also add AM_NDX w=300 overnight condor slippage curve (strictly separate, from Phase 10b!)
    p10b_tr = pd.read_parquet(RESULTS_TABLES / "phase10_0dte_trades.parquet")
    am300 = p10b_tr[(p10b_tr["family"] == "am_otm1pct_condor") & (p10b_tr["target_width_pts"] == 300)].copy()
    am_slip_df = pd.DataFrame(_compute_slippage_curve(am300, "am_otm1pct_ic_w300_AM_NDX", 4))
    am_summary = _summarize_trades(am300, "am_otm1pct_ic_w300_AM_NDX", 300, 4)

    # Experiment B: Trailing-feature & calendar conditioning on key w=300 strategies
    feat_merge_cols = [
        "date", "vol_regime_trailing", "vrp_trailing_vol_30d", "iv_term_slope_91_30",
        "iv_30d_pct_rank_252d", "above_sma20", "above_sma50", "ret_1d_prev",
    ]
    focus_strats = ["bpc_20d_w300", "bpc_15d_w300", "ic_20p10c_w300", "ic_20p20c_w300", "bcd_50d_w300"]
    cond_rows = []
    for sname in focus_strats:
        sub = trades_all[trades_all["strategy_name"] == sname].merge(
            daily_feat[feat_merge_cols], left_on="entry_date", right_on="date", how="left", suffixes=("", "_df")
        )
        n_legs = int(sub["n_legs"].iloc[0])
        sub["is_weekend"] = sub["entry_dte_front"] >= 3
        sub["dow"] = sub["entry_date"].dt.day_name()
        sub["vrp_pos"] = sub["vrp_trailing_vol_30d"] > 0
        sub["term_contango"] = sub["iv_term_slope_91_30"] >= 0
        sub["iv_rank_high"] = sub["iv_30d_pct_rank_252d"] >= 0.50
        sub["prev_day_down"] = sub["ret_1d_prev"] < 0
        sub["period"] = np.where(sub["entry_date"].dt.year <= 2022, "IS_2020_2022", "OOS_2023_2024")

        slices = [
            ("all", "ALL", pd.Series(True, index=sub.index)),
            ("hold_type", "weekday_1d", ~sub["is_weekend"]),
            ("hold_type", "weekend_Fri_Mon", sub["is_weekend"]),
            ("entry_dow", "Monday", sub["dow"] == "Monday"),
            ("entry_dow", "Tuesday", sub["dow"] == "Tuesday"),
            ("entry_dow", "Wednesday", sub["dow"] == "Wednesday"),
            ("entry_dow", "Thursday", sub["dow"] == "Thursday"),
            ("entry_dow", "Friday", sub["dow"] == "Friday"),
            ("regime_trailing", "low", sub["vol_regime_trailing"] == "low"),
            ("regime_trailing", "normal", sub["vol_regime_trailing"] == "normal"),
            ("regime_trailing", "high", sub["vol_regime_trailing"] == "high"),
            ("regime_trailing", "crisis", sub["vol_regime_trailing"] == "crisis"),
            ("vrp_trailing", "vrp<=0", ~sub["vrp_pos"] & sub["vrp_trailing_vol_30d"].notna()),
            ("vrp_trailing", "vrp>0", sub["vrp_pos"] & sub["vrp_trailing_vol_30d"].notna()),
            ("term_structure", "backwardation", ~sub["term_contango"] & sub["iv_term_slope_91_30"].notna()),
            ("term_structure", "contango", sub["term_contango"] & sub["iv_term_slope_91_30"].notna()),
            ("iv_rank_252d", "low_lt_50pct", ~sub["iv_rank_high"] & sub["iv_30d_pct_rank_252d"].notna()),
            ("iv_rank_252d", "high_ge_50pct", sub["iv_rank_high"] & sub["iv_30d_pct_rank_252d"].notna()),
            ("trend_sma50", "below_SMA50", (sub["above_sma50"] == False)),  # noqa: E712
            ("trend_sma50", "above_SMA50", (sub["above_sma50"] == True)),   # noqa: E712
            ("prev_day", "prev_down", sub["prev_day_down"] & sub["ret_1d_prev"].notna()),
            ("prev_day", "prev_up", (~sub["prev_day_down"]) & sub["ret_1d_prev"].notna()),
        ]
        for dim, bucket, msk in slices:
            g = sub.loc[msk]
            if len(g) < 10:
                continue
            pnl50 = g["pnl_mid_gross"] - 0.50 * g["execution_drag"] - n_legs * FEE_PER_LEG
            t_m, p_m = _tstat(g["pnl_mid_gross"])
            t_50, p_50 = _tstat(pnl50)
            cond_rows.append({
                "strategy_name": sname,
                "dimension": dim,
                "bucket": bucket,
                "n": int(len(g)),
                "win_mid_pct": round(100.0 * float((g["pnl_mid_gross"] > 0).mean()), 1),
                "avg_pnl_mid": round(float(g["pnl_mid_gross"].mean()), 2),
                "avg_pnl_50_fee1": round(float(pnl50.mean()), 2),
                "avg_pnl_net": round(float(g["pnl_exec_net"].mean()), 2),
                "sum_pnl_mid": round(float(g["pnl_mid_gross"].sum()), 2),
                "sum_pnl_50_fee1": round(float(pnl50.sum()), 2),
                "sum_pnl_net": round(float(g["pnl_exec_net"].sum()), 2),
                "t_mid": round(t_m, 2),
                "p_mid": round(p_m, 4),
                "t_50_fee1": round(t_50, 2),
                "p_50_fee1": round(p_50, 4),
            })

    cond_df = pd.DataFrame(cond_rows)

    # Save targeted composite rule check (weekend-only + above_SMA50 / put-only / bull-call-debit)
    # Report IS (2020-2022) and OOS (2023-2024) transparently!
    combo_rows = []
    for sname in ["bpc_20d_w300", "bpc_15d_w300", "ic_20p10c_w300", "bcd_50d_w300"]:
        sub = trades_all[trades_all["strategy_name"] == sname].merge(
            daily_feat[feat_merge_cols], left_on="entry_date", right_on="date", how="left", suffixes=("", "_df")
        )
        n_legs = int(sub["n_legs"].iloc[0])
        sub["is_weekend"] = sub["entry_dte_front"] >= 3
        rules = {
            "unfiltered": pd.Series(True, index=sub.index),
            "weekend_only": sub["is_weekend"],
            "above_SMA50": sub["above_sma50"] == True,  # noqa: E712
            "vrp_trailing_pos": sub["vrp_trailing_vol_30d"] > 0,
            "weekend_and_above_SMA50": sub["is_weekend"] & (sub["above_sma50"] == True),  # noqa: E712
            "prev_down": sub["ret_1d_prev"] < 0,
        }
        for rname, msk in rules.items():
            g = sub.loc[msk]
            rdict = _summarize_trades(g, f"{sname}__{rname}", 300, n_legs)
            rdict["base_strategy"] = sname
            rdict["rule"] = rname
            combo_rows.append(rdict)
    combo_df = pd.DataFrame(combo_rows)

    # Save all outputs
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    struct_df.to_csv(RESULTS_TABLES / "phase11_structures.csv", index=False)
    slip_df.to_csv(RESULTS_TABLES / "phase11_slippage_curves.csv", index=False)
    am_slip_df.to_csv(RESULTS_TABLES / "phase11_am_slippage_curve.csv", index=False)
    cond_df.to_csv(RESULTS_TABLES / "phase11_conditioning.csv", index=False)
    combo_df.to_csv(RESULTS_TABLES / "phase11_rule_combos_is_oos.csv", index=False)
    trades_all.to_parquet(RESULTS_TABLES / "phase11_trades.parquet", index=False)
    eq_all.to_parquet(RESULTS_TABLES / "phase11_equity.parquet", index=False)

    elapsed = time.time() - t0
    summary = {
        "elapsed_seconds": round(elapsed, 2),
        "n_pm_runs": len(specs),
        "fee_per_leg": FEE_PER_LEG,
        "all_accounting_passed": True,
        "am_overnight_w300_summary": am_summary,
        "structures": struct_rows,
    }
    (RESULTS_TABLES / "phase11_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nCompleted {len(specs)} PM_NDXP configurations + conditioning + slippage in {elapsed:.1f}s")
    pcols = [
        "strategy_name", "n_trades", "win_rate_mid_pct", "pnl_mid_sum",
        "pnl_50_fee1_sum", "pnl_net_sum", "t_mid", "t_50_fee1", "sharpe_mid",
        "breakeven_alpha_fee1", "is_20_22_50_fee1", "oos_23_24_50_fee1",
    ]
    print("\n=== w=300 STRUCTURES (Sorted by pnl_50_fee1_sum) ===")
    print(struct_df[struct_df["width_pts"] == 300].sort_values("pnl_50_fee1_sum", ascending=False)[pcols].to_string(index=False))
    print("\n=== w=100 STRUCTURES (Sorted by pnl_50_fee1_sum) ===")
    print(struct_df[struct_df["width_pts"] == 100].sort_values("pnl_50_fee1_sum", ascending=False)[pcols].to_string(index=False))
    print("\n=== AM_NDX w=300 OVERNIGHT-GAP SLIPPAGE CURVE (SEPARATE, n=57) ===")
    print(am_slip_df.to_string(index=False))
    print("\n=== KEY CONDITIONING: bpc_20d_w300 & bcd_50d_w300 ===")
    print(cond_df[cond_df["strategy_name"] == "bpc_20d_w300"][["dimension", "bucket", "n", "win_mid_pct", "avg_pnl_mid", "avg_pnl_50_fee1", "avg_pnl_net", "t_mid", "t_50_fee1"]].to_string(index=False))
    print("\n=== KEY RULE COMBOS (IS 2020-2022 vs OOS 2023-2024) ===")
    print(combo_df[["strategy_name", "n_trades", "pnl_mid_sum", "pnl_50_fee1_sum", "t_mid", "t_50_fee1", "is_20_22_50_fee1", "oos_23_24_50_fee1", "breakeven_alpha_fee1"]].to_string(index=False))


if __name__ == "__main__":
    main()
