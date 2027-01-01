"""Phase 17 — $20,000 Account Cap with Max 50% Capital Deployed Per Trade (PM_NDXP, 2020-2024).

Enforces strict real-world small-account constraints:
  - Starting equity: $20,000
  - Max capital at risk per trade: <= 50% of CURRENT account equity (whole contracts, qty >= 1)
  - If 1 contract requires > 50% of current equity -> TRADE IS SKIPPED (counted explicitly!)
  - Idle cash earns daily T-bill rate (r_30d / 252)
  - Max contract cap = 25 contracts (prevents unrealistic liquidity scaling on compounding runs)
  - Re-entry strictly >= t+1 (max 1 open position at a time)
  - Exact fills: 50% half-spread + $1/leg (primary), plus mid (alpha=0) and full B/A (alpha=1.0) audit
  - Also benchmarks against: 50% NDX + 50% T-bills (same 50% rule!), 50% C2_spot + T-bills, and 100% BH NDX.

Note: Also checks how many of Phase 16's 7 headline max-profit winners can even afford 1 lot under the $10k cap!
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data_loading import DATA_PROCESSED, RESULTS_TABLES, load_daily_features, load_processed
from src.phase12_statistical_audit import _bh_adjust, _hac_tstat

MULT = 100.0
START_EQ = 20000.0
MAX_RISK_FRAC = 0.50
MAX_QTY = 25


def _exec_px(bid: float, offer: float, side: int, alpha: float) -> float:
    mid = 0.5 * (bid + offer)
    half = 0.5 * (offer - bid)
    return mid + side * alpha * half


def _load_pm_quotes(max_dte: int = 85) -> dict[pd.Timestamp, pd.DataFrame]:
    t0 = time.time()
    cols = ["date", "exdate", "dte", "cp_flag", "strike", "best_bid", "best_offer", "mid", "delta"]
    by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    tot = 0
    for yr in range(2020, 2025):
        tbl = pq.read_table(
            DATA_PROCESSED / "option_prices.parquet",
            columns=cols,
            filters=[
                ("date", ">=", pd.Timestamp(f"{yr}-01-01")),
                ("date", "<=", pd.Timestamp(f"{yr}-12-31")),
                ("am_settlement", "=", 0),
                ("dte", ">=", 1),
                ("dte", "<=", max_dte),
            ],
        )
        df = tbl.to_pandas()
        df = df[(df["best_offer"] > df["best_bid"]) & (df["mid"] > 0) & df["delta"].notna()].copy()
        tot += len(df)
        for dt, grp in df.groupby("date", sort=False):
            by_date[pd.Timestamp(dt)] = grp
        print(f"  {yr}: loaded {len(df):,} valid PM quotes ({time.time()-t0:.1f}s)")
    print(f"Total PM quotes loaded: {tot:,} ({time.time()-t0:.1f}s)")
    return by_date


def _pick_structure(od: pd.DataFrame, kind: str, width: float, dte_tgt: float, dte_lo: int, dte_hi: int, alpha: float) -> dict | None:
    sub = od[od["dte"].between(dte_lo, dte_hi)]
    if sub.empty:
        return None
    exps = sub[["exdate", "dte"]].drop_duplicates()
    best = exps.iloc[(exps["dte"] - dte_tgt).abs().argmin()]
    exdate = pd.Timestamp(best["exdate"])
    f_dte = int(best["dte"])
    chain = sub[sub["exdate"] == exdate]
    calls = chain[chain["cp_flag"] == "C"]
    puts = chain[chain["cp_flag"] == "P"]

    if kind == "call_debit":
        lp = calls[calls["delta"].between(0.35, 0.65)]
        if lp.empty:
            return None
        lc = lp.iloc[(lp["delta"] - 0.50).abs().argmin()]
        lk = float(lc["strike"])
        sp = calls[calls["strike"] > lk]
        if sp.empty:
            return None
        sc = sp.iloc[(sp["strike"] - (lk + width)).abs().argmin()]
        sk = float(sc["strike"])
        act_w = sk - lk
        if act_w <= 0 or act_w > width * 1.6:
            return None
        d0 = _exec_px(lc["best_bid"], lc["best_offer"], +1, alpha) - _exec_px(sc["best_bid"], sc["best_offer"], -1, alpha)
        if not (0.05 < d0 < act_w):
            return None
        return {"exdate": exdate, "entry_dte": f_dte, "kind": "call_debit", "n_legs": 2,
                "legs": [(1, lk, +1), (1, sk, -1)], "cost_or_credit": d0, "risk_1lot": d0 * MULT,
                "act_w": act_w, "delta_1lot": (float(lc["delta"]) - float(sc["delta"])) * MULT}

    if kind == "put_credit":
        sp = puts[puts["delta"].between(-0.30, -0.10)]
        if sp.empty:
            return None
        sc = sp.iloc[(sp["delta"] + 0.20).abs().argmin()]
        sk = float(sc["strike"])
        lp = puts[puts["strike"] < sk]
        if lp.empty:
            return None
        lc = lp.iloc[(lp["strike"] - (sk - width)).abs().argmin()]
        lk = float(lc["strike"])
        act_w = sk - lk
        if act_w <= 0 or act_w > width * 1.6:
            return None
        c0 = _exec_px(sc["best_bid"], sc["best_offer"], -1, alpha) - _exec_px(lc["best_bid"], lc["best_offer"], +1, alpha)
        if not (0.05 < c0 < act_w):
            return None
        return {"exdate": exdate, "entry_dte": f_dte, "kind": "put_credit", "n_legs": 2,
                "legs": [(0, sk, -1), (0, lk, +1)], "cost_or_credit": c0, "risk_1lot": (act_w - c0) * MULT,
                "act_w": act_w, "delta_1lot": (float(lc["delta"]) - float(sc["delta"])) * MULT}

    if kind == "iron_condor":
        sp_p = puts[puts["delta"].between(-0.30, -0.10)]
        sc_p = calls[calls["delta"].between(0.10, 0.30)]
        if sp_p.empty or sc_p.empty:
            return None
        sp = sp_p.iloc[(sp_p["delta"] + 0.20).abs().argmin()]
        sc = sc_p.iloc[(sc_p["delta"] - 0.20).abs().argmin()]
        spk, sck = float(sp["strike"]), float(sc["strike"])
        if sck <= spk:
            return None
        lp_p = puts[puts["strike"] < spk]
        lc_p = calls[calls["strike"] > sck]
        if lp_p.empty or lc_p.empty:
            return None
        lp = lp_p.iloc[(lp_p["strike"] - (spk - width)).abs().argmin()]
        lc = lc_p.iloc[(lc_p["strike"] - (sck + width)).abs().argmin()]
        pw, cw = spk - float(lp["strike"]), float(lc["strike"]) - sck
        max_w = max(pw, cw)
        if max_w <= 0 or max_w > width * 1.6:
            return None
        c0 = (_exec_px(sp["best_bid"], sp["best_offer"], -1, alpha)
              - _exec_px(lp["best_bid"], lp["best_offer"], +1, alpha)
              + _exec_px(sc["best_bid"], sc["best_offer"], -1, alpha)
              - _exec_px(lc["best_bid"], lc["best_offer"], +1, alpha))
        if not (0.05 < c0 < max_w):
            return None
        return {"exdate": exdate, "entry_dte": f_dte, "kind": "iron_condor", "n_legs": 4,
                "legs": [(0, spk, -1), (0, float(lp["strike"]), +1), (1, sck, -1), (1, float(lc["strike"]), +1)],
                "cost_or_credit": c0, "risk_1lot": (max_w - c0) * MULT,
                "act_w": max_w, "delta_1lot": (-float(sp["delta"]) + float(lp["delta"]) - float(sc["delta"]) + float(lc["delta"])) * MULT}

    if kind == "bear_call_credit":
        sc_p = calls[calls["delta"].between(0.10, 0.30)]
        if sc_p.empty:
            return None
        sc = sc_p.iloc[(sc_p["delta"] - 0.20).abs().argmin()]
        sk = float(sc["strike"])
        lc_p = calls[calls["strike"] > sk]
        if lc_p.empty:
            return None
        lc = lc_p.iloc[(lc_p["strike"] - (sk + width)).abs().argmin()]
        lk = float(lc["strike"])
        act_w = lk - sk
        if act_w <= 0 or act_w > width * 1.6:
            return None
        c0 = _exec_px(sc["best_bid"], sc["best_offer"], -1, alpha) - _exec_px(lc["best_bid"], lc["best_offer"], +1, alpha)
        if not (0.05 < c0 < act_w):
            return None
        return {"exdate": exdate, "entry_dte": f_dte, "kind": "bear_call_credit", "n_legs": 2,
                "legs": [(1, sk, -1), (1, lk, +1)], "cost_or_credit": c0, "risk_1lot": (act_w - c0) * MULT,
                "act_w": act_w, "delta_1lot": (-float(sc["delta"]) + float(lc["delta"])) * MULT}

    raise ValueError(kind)


def _settle_value_1lot(picked: dict, settle_spot: float) -> float:
    kind = picked["kind"]
    val = 0.0
    for cp_i, k, sgn in picked["legs"]:
        intr = max(settle_spot - k, 0.0) if cp_i == 1 else max(k - settle_spot, 0.0)
        val += sgn * intr
    if kind == "call_debit":
        return (val - picked["cost_or_credit"]) * MULT
    # credit spreads / IC: val <= 0 is liability paid at expiry
    return (picked["cost_or_credit"] + val) * MULT


def _sim_small_acct(
    by_date: dict[pd.Timestamp, pd.DataFrame],
    trading_dates: list[pd.Timestamp],
    date_to_idx: dict[pd.Timestamp, int],
    spot_close: dict[pd.Timestamp, float],
    rf_daily: np.ndarray,
    sig_bool: np.ndarray,
    name: str,
    kind: str,
    width: float,
    dte_tgt: float,
    dte_lo: int,
    dte_hi: int,
    alpha: float = 0.5,
    fee_per_leg: float = 1.0,
    compound: bool = True,
) -> tuple[dict, pd.DataFrame]:
    eq = START_EQ
    eq_curve = np.full(len(trading_dates), START_EQ, dtype=np.float64)
    i = 0
    n_days = len(trading_dates)
    trades = []
    skipped_budget = 0
    skipped_no_opt = 0
    last_eq_idx = 0

    while i < n_days - 2:
        # Accrue T-bill interest on idle cash from last_eq_idx..i
        for jj in range(last_eq_idx + 1, i + 1):
            eq *= (1.0 + rf_daily[jj])
            eq_curve[jj] = eq
        last_eq_idx = i

        if not sig_bool[i] or eq <= 500.0:
            i += 1
            continue
        od = by_date.get(trading_dates[i])
        if od is None or od.empty:
            skipped_no_opt += 1
            i += 1
            continue
        picked = _pick_structure(od, kind, width, dte_tgt, dte_lo, dte_hi, alpha)
        if picked is None:
            skipped_no_opt += 1
            i += 1
            continue

        budget = MAX_RISK_FRAC * eq
        risk_1 = picked["risk_1lot"]
        if risk_1 <= 0 or risk_1 > budget:
            skipped_budget += 1
            i += 1
            continue
        qty = int(budget // risk_1) if compound else 1
        qty = max(1, min(qty, MAX_QTY))

        exdate = picked["exdate"]
        if exdate in date_to_idx:
            exp_idx = date_to_idx[exdate]
        else:
            cands = [k for k in range(i + 1, n_days) if trading_dates[k] >= exdate]
            if not cands:
                break
            exp_idx = cands[0]
        if exp_idx <= i:
            i += 1
            continue

        # Cash-settled at PM expiry (open fee only, $0 close fee)
        fee_tot = picked["n_legs"] * fee_per_leg * qty
        settle = spot_close[trading_dates[exp_idx]]
        pnl_1 = _settle_value_1lot(picked, settle)
        pnl_tot = pnl_1 * qty - fee_tot

        # Accrue T-bills ONLY on idle (uncommitted) cash during holding period!
        deployed = qty * risk_1
        idle_frac = max(0.0, 1.0 - deployed / max(eq, 1.0))
        eq_start = eq
        for jj in range(i + 1, exp_idx + 1):
            eq *= (1.0 + idle_frac * rf_daily[jj])
            eq_curve[jj] = eq
        eq = max(eq + pnl_tot, 0.0)
        eq_curve[exp_idx] = eq
        last_eq_idx = exp_idx

        trades.append({
            "strategy": name,
            "entry_date": trading_dates[i],
            "exit_date": trading_dates[exp_idx],
            "qty": qty,
            "deployed_usd": deployed,
            "risk_1lot": risk_1,
            "eq_before": eq_start,
            "eq_after": eq,
            "pnl_tot": pnl_tot,
            "roi_deployed_pct": pnl_tot / max(deployed, 1.0) * 100.0,
            "year": trading_dates[i].year,
        })
        i = exp_idx + 1

    # Fill tail days with T-bills
    for jj in range(last_eq_idx + 1, n_days):
        eq *= (1.0 + rf_daily[jj])
        eq_curve[jj] = eq

    tdf = pd.DataFrame(trades)
    rets = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-9)
    ex_r = rets - rf_daily[1:]
    peak = np.maximum.accumulate(eq_curve)
    dd = eq_curve / peak - 1.0
    mdd_pct = float(dd.min() * 100.0)
    cagr = float((eq_curve[-1] / START_EQ) ** (252.0 / (n_days - 1)) - 1.0) * 100.0
    sr = float(np.mean(ex_r) / np.std(ex_r, ddof=1) * np.sqrt(252.0)) if np.std(ex_r, ddof=1) > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd_pct)) if mdd_pct < -1e-3 else 0.0

    if not tdf.empty:
        pnl_a = tdf["pnl_tot"].to_numpy()
        roi_a = tdf["roi_deployed_pct"].to_numpy()
        _, t_roi, p_roi = _hac_tstat(roi_a, lags=0)
        is_pnl = float(tdf.loc[tdf["year"] <= 2022, "pnl_tot"].sum())
        oos_pnl = float(tdf.loc[tdf["year"] >= 2023, "pnl_tot"].sum())
        win_pct = float((pnl_a > 0).mean() * 100.0)
        avg_risk = float(tdf["risk_1lot"].mean())
        avg_qty = float(tdf["qty"].mean())
        n_tr = len(tdf)
    else:
        t_roi, p_roi, is_pnl, oos_pnl, win_pct, avg_risk, avg_qty, n_tr = 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0

    summary = {
        "strategy": name,
        "kind": kind,
        "width": int(width),
        "dte": int(dte_tgt),
        "mode": "compound" if compound else "fixed_1lot",
        "alpha": alpha,
        "n_trades": n_tr,
        "skipped_budget": skipped_budget,
        "skipped_no_opt": skipped_no_opt,
        "avg_risk_1lot": round(avg_risk, 0),
        "avg_qty": round(avg_qty, 2),
        "start_eq": START_EQ,
        "end_eq": round(float(eq_curve[-1]), 0),
        "net_profit": round(float(eq_curve[-1] - START_EQ), 0),
        "total_ret_pct": round(float((eq_curve[-1] / START_EQ - 1.0) * 100.0), 1),
        "cagr_pct": round(cagr, 2),
        "min_eq": round(float(eq_curve.min()), 0),
        "max_dd_pct": round(mdd_pct, 2),
        "calmar": round(calmar, 3),
        "excess_sharpe": round(sr, 3),
        "win_pct": round(win_pct, 1),
        "t_roi": round(t_roi, 2),
        "p_roi": float(p_roi),
        "is_20_22_pnl": round(is_pnl, 0),
        "oos_23_24_pnl": round(oos_pnl, 0),
    }
    return summary, pd.DataFrame({"date": trading_dates, "equity": eq_curve})


def _benchmark_spot(trading_dates: list[pd.Timestamp], close_arr: np.ndarray, rf_daily: np.ndarray, w: np.ndarray, name: str) -> tuple[dict, pd.DataFrame]:
    ret = np.r_[0.0, np.diff(close_arr) / close_arr[:-1]]
    cost = np.abs(np.diff(np.r_[0.0, w])) * 0.0001
    r_tot = w * ret + (1.0 - w) * rf_daily - cost
    eq_curve = START_EQ * np.cumprod(1.0 + r_tot)
    ex_r = r_tot[1:] - rf_daily[1:]
    dd = eq_curve / np.maximum.accumulate(eq_curve) - 1.0
    mdd = float(dd.min() * 100.0)
    cagr = float((eq_curve[-1] / START_EQ) ** (252.0 / (len(trading_dates) - 1)) - 1.0) * 100.0
    sr = float(np.mean(ex_r) / np.std(ex_r, ddof=1) * np.sqrt(252.0)) if np.std(ex_r, ddof=1) > 1e-12 else 0.0
    return {
        "strategy": name, "kind": "benchmark", "width": 0, "dte": 0, "mode": "daily",
        "alpha": 0.0, "n_trades": int(np.sum(np.abs(np.diff(w)) > 0)),
        "skipped_budget": 0, "skipped_no_opt": 0, "avg_risk_1lot": 0, "avg_qty": 0,
        "start_eq": START_EQ, "end_eq": round(float(eq_curve[-1]), 0),
        "net_profit": round(float(eq_curve[-1] - START_EQ), 0),
        "total_ret_pct": round(float((eq_curve[-1] / START_EQ - 1.0) * 100.0), 1),
        "cagr_pct": round(cagr, 2), "min_eq": round(float(eq_curve.min()), 0),
        "max_dd_pct": round(mdd, 2), "calmar": round(cagr / abs(mdd), 3) if mdd < -1e-4 else 0.0,
        "excess_sharpe": round(sr, 3), "win_pct": np.nan, "t_roi": np.nan, "p_roi": 1.0,
        "is_20_22_pnl": round(float(eq_curve[pd.to_datetime(trading_dates).year == 2022][-1] - START_EQ), 0),
        "oos_23_24_pnl": round(float(eq_curve[-1] - eq_curve[pd.to_datetime(trading_dates).year == 2022][-1]), 0),
    }, pd.DataFrame({"date": trading_dates, "equity": eq_curve})


def main() -> None:
    t0 = time.time()
    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)
    trading_dates = [pd.Timestamp(d) for d in spot["date"]]
    date_to_idx = {d: idx for idx, d in enumerate(trading_dates)}
    spot_close = dict(zip(trading_dates, spot["close"].astype(float)))
    close_arr = spot["close"].to_numpy(dtype=float)
    rf_daily = (feat["r_30d"].ffill().fillna(0.0).to_numpy(dtype=float)) / 252.0

    # Zero-lookahead signals
    c = spot["close"]
    sma20 = c.rolling(20).mean()
    sma30 = c.rolling(30).mean()
    sma50 = c.rolling(50).mean()
    ret5 = c.pct_change(5)
    ivr = feat["iv_30d_pct_rank_252d"]
    inv = feat["is_term_inverted"].fillna(False).astype(bool)

    sigs = {
        "E01_always": np.ones(len(c), dtype=bool),
        "E03_below_sma30": (c < sma30).fillna(False).to_numpy(dtype=bool),
        "E04_sma30_cross": ((c > sma30) & (c.shift(1) <= sma30.shift(1))).fillna(False).to_numpy(dtype=bool),
        "E07_sma30_lowiv": ((c > sma30) & (ivr < 0.50)).fillna(False).to_numpy(dtype=bool),
        "E08_sma20_lowiv": ((c > sma20) & (ivr < 0.50)).fillna(False).to_numpy(dtype=bool),
        "E09_sma50_pb": ((c > sma50) & (ret5 < 0)).fillna(False).to_numpy(dtype=bool),
        "E15_inverted": inv.to_numpy(dtype=bool),
    }

    by_date = _load_pm_quotes(max_dte=46)

    # Focused, realistic <=$10k-risk menu across defined-risk spreads & condors
    configs = [
        # Call debit spreads ($50, $100, $150 wide — fit inside $10k!)
        ("CD_14D_w50_E01",  "call_debit", 50,  14, 11, 17, "E01_always"),
        ("CD_14D_w100_E01", "call_debit", 100, 14, 11, 17, "E01_always"),
        ("CD_14D_w150_E01", "call_debit", 150, 14, 11, 17, "E01_always"),
        ("CD_14D_w100_E08", "call_debit", 100, 14, 11, 17, "E08_sma20_lowiv"),
        ("CD_14D_w150_E08", "call_debit", 150, 14, 11, 17, "E08_sma20_lowiv"),
        ("CD_28D_w100_E01", "call_debit", 100, 28, 25, 31, "E01_always"),
        ("CD_28D_w100_E07", "call_debit", 100, 28, 25, 31, "E07_sma30_lowiv"),
        ("CD_28D_w100_E08", "call_debit", 100, 28, 25, 31, "E08_sma20_lowiv"),
        ("CD_28D_w150_E08", "call_debit", 150, 28, 25, 31, "E08_sma20_lowiv"),
        ("CD_28D_w100_E09", "call_debit", 100, 28, 25, 31, "E09_sma50_pb"),
        ("CD_42D_w100_E08", "call_debit", 100, 42, 39, 45, "E08_sma20_lowiv"),
        # Put credit spreads ($50, $100 wide)
        ("BPC_28D_w50_E01",  "put_credit", 50,  28, 25, 31, "E01_always"),
        ("BPC_28D_w100_E01", "put_credit", 100, 28, 25, 31, "E01_always"),
        ("BPC_28D_w100_E04", "put_credit", 100, 28, 25, 31, "E04_sma30_cross"),
        ("BPC_28D_w100_E15", "put_credit", 100, 28, 25, 31, "E15_inverted"),
        ("BPC_42D_w100_E15", "put_credit", 100, 42, 39, 45, "E15_inverted"),
        # Iron Condors ($50, $100 wide — testing Phase 16's E15 & E04 winners shrunk to <=$10k!)
        ("IC_28D_w50_E01",  "iron_condor", 50,  28, 25, 31, "E01_always"),
        ("IC_28D_w100_E01", "iron_condor", 100, 28, 25, 31, "E01_always"),
        ("IC_28D_w100_E04", "iron_condor", 100, 28, 25, 31, "E04_sma30_cross"),
        ("IC_28D_w100_E15", "iron_condor", 100, 28, 25, 31, "E15_inverted"),
        ("IC_42D_w50_E15",  "iron_condor", 50,  42, 39, 45, "E15_inverted"),
        ("IC_42D_w100_E15", "iron_condor", 100, 42, 39, 45, "E15_inverted"),
        ("IC_42D_w100_E04", "iron_condor", 100, 42, 39, 45, "E04_sma30_cross"),
        # Bear call credit spread ($100 wide)
        ("BCC_28D_w100_E03", "bear_call_credit", 100, 28, 25, 31, "E03_below_sma30"),
        ("BCC_28D_w100_E15", "bear_call_credit", 100, 28, 25, 31, "E15_inverted"),
    ]

    rows_comp, rows_1lot, rows_fullba = [], [], []
    eq_keep = {}

    for nm, kind, w, dtgt, dlo, dhi, sig_k in configs:
        sc, ec = _sim_small_acct(by_date, trading_dates, date_to_idx, spot_close, rf_daily, sigs[sig_k], nm, kind, w, dtgt, dlo, dhi, alpha=0.5, fee_per_leg=1.0, compound=True)
        s1, e1 = _sim_small_acct(by_date, trading_dates, date_to_idx, spot_close, rf_daily, sigs[sig_k], nm, kind, w, dtgt, dlo, dhi, alpha=0.5, fee_per_leg=1.0, compound=False)
        sf, _  = _sim_small_acct(by_date, trading_dates, date_to_idx, spot_close, rf_daily, sigs[sig_k], nm, kind, w, dtgt, dlo, dhi, alpha=1.0, fee_per_leg=1.0, compound=True)
        rows_comp.append(sc)
        rows_1lot.append(s1)
        rows_fullba.append(sf)
        eq_keep[nm] = ec["equity"].to_numpy()

    # Benchmarks with EXACT same $20k & 50% cap
    b_50, eq_b50 = _benchmark_spot(trading_dates, close_arr, rf_daily, np.full(len(trading_dates), 0.50), "BM_50pct_NDX_50pct_TBill")
    w_c2_50 = pd.Series(sigs["E08_sma20_lowiv"]).shift(1).infer_objects(copy=False).fillna(False).to_numpy(dtype=float) * 0.50
    b_c2, eq_bc2 = _benchmark_spot(trading_dates, close_arr, rf_daily, w_c2_50, "BM_50pct_C2_50pct_TBill")
    b_100, eq_b100 = _benchmark_spot(trading_dates, close_arr, rf_daily, np.full(len(trading_dates), 1.00), "BM_100pct_BH_NDX")
    b_tb, eq_btb = _benchmark_spot(trading_dates, close_arr, rf_daily, np.zeros(len(trading_dates)), "BM_100pct_TBills")

    comp_df = pd.DataFrame(rows_comp)
    comp_df["bh_q_roi"] = _bh_adjust(comp_df["p_roi"].to_numpy())
    lot1_df = pd.DataFrame(rows_1lot)
    fullba_df = pd.DataFrame(rows_fullba)
    bench_df = pd.DataFrame([b_tb, b_50, b_c2, b_100])

    # Save equity curves for plotting
    eq_all = pd.DataFrame({"date": trading_dates, "BM_50pct_NDX": eq_b50["equity"], "BM_50pct_C2": eq_bc2["equity"], "BM_100pct_NDX": eq_b100["equity"], "BM_TBills": eq_btb["equity"], **eq_keep})

    # Phase 16 headline winners affordability check on $10k budget
    p16_w = pd.read_csv(RESULTS_TABLES / "phase16_winners_audit.csv")
    afford = p16_w[["structure", "dte_bucket", "entry_rule", "exit_rule", "avg_cap", "net50_sum"]].copy()
    afford["fits_10k_cap"] = afford["avg_cap"] <= 10000.0
    afford["x_over_budget"] = (afford["avg_cap"] / 10000.0).round(2)

    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(RESULTS_TABLES / "phase17_20k_compound_50pct.csv", index=False)
    lot1_df.to_csv(RESULTS_TABLES / "phase17_20k_fixed1lot_50pct.csv", index=False)
    fullba_df.to_csv(RESULTS_TABLES / "phase17_20k_fullba_compound.csv", index=False)
    bench_df.to_csv(RESULTS_TABLES / "phase17_benchmarks.csv", index=False)
    afford.to_csv(RESULTS_TABLES / "phase17_p16_affordability.csv", index=False)
    eq_all.to_parquet(RESULTS_TABLES / "phase17_equity_curves.parquet", index=False)

    print(f"\n=== PHASE 17 COMPLETE ({time.time()-t0:.1f}s) — $20,000 ACCOUNT, MAX 50% DEPLOYED ($10k start) ===")
    print("\n--- BENCHMARKS ($20,000 start) ---")
    bcols = ["strategy", "end_eq", "net_profit", "total_ret_pct", "cagr_pct", "max_dd_pct", "calmar", "excess_sharpe"]
    print(bench_df[bcols].to_string(index=False))

    print("\n--- CAN $20k (50% = $10k CAP) AFFORD PHASE 16'S HEADLINE WINNERS? ---")
    print(afford.to_string(index=False))

    print("\n--- COMPOUNDING ($20k start, max 50% equity, cap 25 lots, 50%+$1/leg) — SORTED BY END EQUITY ---")
    scols = ["strategy", "n_trades", "skipped_budget", "avg_risk_1lot", "avg_qty", "end_eq", "cagr_pct", "min_eq", "max_dd_pct", "calmar", "excess_sharpe", "win_pct", "t_roi", "bh_q_roi", "is_20_22_pnl", "oos_23_24_pnl"]
    print(comp_df.sort_values("end_eq", ascending=False)[scols].to_string(index=False))

    print("\n--- FULL B/A (alpha=1.0, $1/leg) STRESS CHECK — TOP 10 FROM COMPOUND ---")
    top_names = comp_df.sort_values("end_eq", ascending=False).head(10)["strategy"].tolist()
    print(fullba_df[fullba_df["strategy"].isin(top_names)].set_index("strategy").loc[top_names][["n_trades", "skipped_budget", "end_eq", "cagr_pct", "max_dd_pct", "excess_sharpe"]].to_string())

    print("\n--- FIXED 1-LOT (NO COMPOUNDING, <= 50% equity, 50%+$1/leg) — TOP 10 ---")
    print(lot1_df.sort_values("end_eq", ascending=False).head(10)[["strategy", "n_trades", "skipped_budget", "avg_risk_1lot", "end_eq", "cagr_pct", "min_eq", "max_dd_pct", "excess_sharpe"]].to_string(index=False))


if __name__ == "__main__":
    main()
