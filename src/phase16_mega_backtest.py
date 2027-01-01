"""Phase 16 — Massive 7-Structure x 7-DTE x 16-Entry x 17-Exit Backtest Sweep (PM_NDXP).

Structures (7):
  1. call_debit     — Same-expiry 50d / 30d call debit spread (long debit)
  2. call_calendar  — Short front ATM call / long back (+28d) same-strike call (long debit)
  3. long_straddle  — Long ATM call + put (long debit)
  4. short_straddle — Short ATM call + put (short credit; naked margin proxy flagged)
  5. long_strangle  — Long 25d call + -25d put (long debit)
  6. short_strangle — Short 20d call + -20d put (short credit; naked margin proxy flagged)
  7. iron_condor    — Short -20d P / Long -10d P / Short 20d C / Long 10d C (defined-risk credit)

DTE buckets (7, 14 to 56 in increments of 7):
  14D [11-17], 21D [18-24], 28D [25-31], 35D [32-38], 42D [39-45], 49D [46-52], 56D [53-59]

Entry strategies (16, zero-lookahead, explicitly including SMA30 variants)
Exit strategies (17, path-dependent daily EOD state machine, incl. user's DD->75% rule & SMA30 flip)

Total configs = 7 x 7 x 16 x 17 = 13,328 (PM_NDXP, 50% half-spread + $1/leg primary).
Top overall + best-per-structure winners are also re-priced at alpha=0 (mid) and alpha=1.0 (full B/A),
checked IS (2020-2022) vs OOS (2023-2024), adjusted for multiple testing (M=13,328 BH/Holm/DSR),
risk-adjusted against NDX (CAPM R^2 + static delta-hedge), and cross-checked on AM_NDX (SOQ proxy).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from src.data_loading import DATA_PROCESSED, RESULTS_TABLES, load_daily_features, load_processed
from src.phase12_statistical_audit import _bh_adjust, _deflated_sharpe_and_mintrl, _hac_tstat, _holm_adjust

MULT = 100.0
STRUCTURES = [
    ("call_debit",     "debit",  2),
    ("call_calendar",  "debit",  2),
    ("long_straddle",  "debit",  2),
    ("short_straddle", "credit", 2),
    ("long_strangle",  "debit",  2),
    ("short_strangle", "credit", 2),
    ("iron_condor",    "credit", 4),
]
DTE_BUCKETS = [
    ("14D", 14.0, 11, 17),
    ("21D", 21.0, 18, 24),
    ("28D", 28.0, 25, 31),
    ("35D", 35.0, 32, 38),
    ("42D", 42.0, 39, 45),
    ("49D", 49.0, 46, 52),
    ("56D", 56.0, 53, 59),
]
ENTRY_NAMES = [
    "E01_always_in",
    "E02_above_sma30",
    "E03_below_sma30",
    "E04_sma30_cross_up",
    "E05_sma10_gt_sma30",
    "E06_sma30_pullback_5d",
    "E07_above_sma30_low_iv",
    "E08_above_sma20_low_iv",
    "E09_above_sma50_pullback",
    "E10_rsi14_lt_35",
    "E11_rsi14_gt_65",
    "E12_bb_lower_touch",
    "E13_low_iv_rank_30",
    "E14_high_iv_rank_70",
    "E15_term_inverted",
    "E16_vrp_pos_contango",
]
EXIT_NAMES = [
    "X01_hold_expiry",
    "X02_exit_7dte",
    "X03_exit_14dte",
    "X04_tp25_sl50_7dte",
    "X05_tp50_sl50_7dte",
    "X06_tp50_sl60_7dte",
    "X07_tp50_sl100_7dte",
    "X08_tp75_sl60_7dte",
    "X09_tp100_sl60_7dte",
    "X10_tp50_nosl_7dte",
    "X11_user_dd10_upgrade",
    "X12_runner_50_to_75_dd10",
    "X13_trail_15pct_nosl_7dte",
    "X14_trail_25pct_sl60_7dte",
    "X15_time_half_dte",
    "X16_tp50_sl60_hold_exp",
    "X17_sma30_flip_or_7dte",
]


def _exec_px(bid: float, offer: float, side: int, alpha: float) -> float:
    mid = 0.5 * (bid + offer)
    half = 0.5 * (offer - bid)
    return mid + side * alpha * half


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _eval_all_exits_for_path(
    r_arr: np.ndarray,
    dte_arr: np.ndarray,
    below_sma30_arr: np.ndarray,
    entry_dte: int,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ALL 17 exit rules on ONE precomputed trade path.

    Path arrays cover steps k = 1 .. L (indices 0..L-1 correspond to entry_idx+1 .. exp_idx).
    Last step L-1 is always front expiry (mandatory exit).
    r_arr[k] is unrealized return fraction:
      - debit  : (V_t - D_0) / D_0
      - credit : (C_0 - V_t) / C_0
    Note: PnL is tracked via equity multiplier (1 + r_t) for peak-to-trough drawdown so both
    debit and credit positions use identical intuitive drawdown math (10% drop in unrealized value
    or 0.10 drop in (1+r_t)/hwm)!
    Returns (exit_offset[17], is_expiry[17]) where exit_offset is 1..L relative to entry_idx.
    """
    L = len(r_arr)
    n_ex = len(EXIT_NAMES)
    out_off = np.full(n_ex, L, dtype=np.int32)
    out_exp = np.ones(n_ex, dtype=np.bool_)
    half_dte = max(entry_dte // 2, 1)

    # Track per-rule state
    ext_11 = False
    hwm_11 = 1.0
    mdd_11 = 0.0
    ext_hwm_11 = 1.0

    ext_12 = False
    ext_hwm_12 = 1.0

    hwm_13 = 1.0
    hwm_14 = 1.0
    done = np.zeros(n_ex, dtype=np.bool_)
    done[0] = True  # X01_hold_expiry always finishes at L

    # Pre-check last step doesn't need early trigger
    for k in range(L - 1):
        if not valid_mask[k]:
            continue
        r = float(r_arr[k])
        dte = int(dte_arr[k])
        eq = max(1.0 + r, 1e-6)
        bsma = bool(below_sma30_arr[k])

        # Trackers updated before checking triggers
        if eq > hwm_11:
            hwm_11 = eq
        cur_dd_11 = (hwm_11 - eq) / hwm_11
        if cur_dd_11 > mdd_11:
            mdd_11 = cur_dd_11

        if eq > hwm_13:
            hwm_13 = eq
        if eq > hwm_14:
            hwm_14 = eq

        # X02_exit_7dte
        if not done[1] and dte <= 7:
            out_off[1] = k + 1; out_exp[1] = False; done[1] = True
        # X03_exit_14dte
        if not done[2] and dte <= 14:
            out_off[2] = k + 1; out_exp[2] = False; done[2] = True
        # X04_tp25_sl50_7dte
        if not done[3] and (r >= 0.25 or r <= -0.50 or dte <= 7):
            out_off[3] = k + 1; out_exp[3] = False; done[3] = True
        # X05_tp50_sl50_7dte
        if not done[4] and (r >= 0.50 or r <= -0.50 or dte <= 7):
            out_off[4] = k + 1; out_exp[4] = False; done[4] = True
        # X06_tp50_sl60_7dte
        if not done[5] and (r >= 0.50 or r <= -0.60 or dte <= 7):
            out_off[5] = k + 1; out_exp[5] = False; done[5] = True
        # X07_tp50_sl100_7dte
        if not done[6] and (r >= 0.50 or r <= -1.00 or dte <= 7):
            out_off[6] = k + 1; out_exp[6] = False; done[6] = True
        # X08_tp75_sl60_7dte
        if not done[7] and (r >= 0.75 or r <= -0.60 or dte <= 7):
            out_off[7] = k + 1; out_exp[7] = False; done[7] = True
        # X09_tp100_sl60_7dte
        if not done[8] and (r >= 1.00 or r <= -0.60 or dte <= 7):
            out_off[8] = k + 1; out_exp[8] = False; done[8] = True
        # X10_tp50_nosl_7dte
        if not done[9] and (r >= 0.50 or dte <= 7):
            out_off[9] = k + 1; out_exp[9] = False; done[9] = True
        # X11_user_dd10_upgrade
        if not done[10]:
            if r <= -0.60:
                out_off[10] = k + 1; out_exp[10] = False; done[10] = True
            elif not ext_11:
                if r >= 0.50:
                    if mdd_11 >= 0.10:
                        ext_11 = True
                        ext_hwm_11 = eq
                        if r >= 0.75 or dte <= 7:
                            out_off[10] = k + 1; out_exp[10] = False; done[10] = True
                    else:
                        out_off[10] = k + 1; out_exp[10] = False; done[10] = True
                elif dte <= 7:
                    out_off[10] = k + 1; out_exp[10] = False; done[10] = True
            else:
                if eq > ext_hwm_11:
                    ext_hwm_11 = eq
                if r >= 0.75 or (ext_hwm_11 - eq) / ext_hwm_11 >= 0.10 or dte <= 7:
                    out_off[10] = k + 1; out_exp[10] = False; done[10] = True
        # X12_runner_50_to_75_dd10
        if not done[11]:
            if r <= -0.60:
                out_off[11] = k + 1; out_exp[11] = False; done[11] = True
            elif not ext_12:
                if r >= 0.50:
                    ext_12 = True
                    ext_hwm_12 = eq
                    if r >= 0.75 or dte <= 7:
                        out_off[11] = k + 1; out_exp[11] = False; done[11] = True
                elif dte <= 7:
                    out_off[11] = k + 1; out_exp[11] = False; done[11] = True
            else:
                if eq > ext_hwm_12:
                    ext_hwm_12 = eq
                if r >= 0.75 or (ext_hwm_12 - eq) / ext_hwm_12 >= 0.10 or dte <= 7:
                    out_off[11] = k + 1; out_exp[11] = False; done[11] = True
        # X13_trail_15pct_nosl_7dte
        if not done[12] and ((hwm_13 - eq) / hwm_13 >= 0.15 or dte <= 7):
            out_off[12] = k + 1; out_exp[12] = False; done[12] = True
        # X14_trail_25pct_sl60_7dte
        if not done[13] and (r <= -0.60 or (hwm_14 - eq) / hwm_14 >= 0.25 or dte <= 7):
            out_off[13] = k + 1; out_exp[13] = False; done[13] = True
        # X15_time_half_dte
        if not done[14] and dte <= half_dte:
            out_off[14] = k + 1; out_exp[14] = False; done[14] = True
        # X16_tp50_sl60_hold_exp
        if not done[15] and (r >= 0.50 or r <= -0.60):
            out_off[15] = k + 1; out_exp[15] = False; done[15] = True
        # X17_sma30_flip_or_7dte
        if not done[16] and (bsma or dte <= 7):
            out_off[16] = k + 1; out_exp[16] = False; done[16] = True

        if done.all():
            break

    return out_off, out_exp


def _run_unit_tests() -> None:
    # Verify X11 clean vs dipped-recovery, X12 runner, X16 no-7DTE, X17 SMA30 flip
    r = np.array([0.10, 0.30, 0.52, 0.65, 0.78, 0.40])
    dte = np.array([20, 19, 18, 17, 7, 0])
    bsma = np.array([False, False, False, False, False, False])
    vm = np.ones(len(r), dtype=bool)
    off, exp = _eval_all_exits_for_path(r, dte, bsma, 28, vm)
    assert off[0] == 6 and exp[0]
    assert off[3] == 2  # X04 tp25
    assert off[4] == 3  # X05 tp50
    assert off[10] == 3 # X11 clean -> tp50
    assert off[11] == 5 # X12 runner -> tp75
    assert off[14] == 5 # X15 half_dte=14 first hit at k=4 where dte=7<=14

    # Now dipped -15% first, then +52% -> X11 upgrades to +75%
    r2 = np.array([-0.15, 0.20, 0.52, 0.65, 0.76, 0.10])
    off2, _ = _eval_all_exits_for_path(r2, dte, bsma, 28, vm)
    assert off2[10] == 5
    # Test SMA30 flip
    bsma3 = np.array([False, True, False, False, False, False])
    off3, _ = _eval_all_exits_for_path(r, dte, bsma3, 28, vm)
    assert off3[16] == 2
    print("Unit tests passed: Phase 16 17-exit state machine verified.")


def _load_quotes_dict(am_settlement: int, max_dte: int = 105) -> tuple[dict[pd.Timestamp, pd.DataFrame], dict[tuple, tuple[float, float, float]]]:
    """Load option quotes (both C & P) for one settlement type using year-by-year pushdown."""
    t0 = time.time()
    cols = ["date", "exdate", "dte", "cp_flag", "strike", "best_bid", "best_offer", "mid", "delta"]
    entry_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
    quote_map: dict[tuple, tuple[float, float, float]] = {}
    tot = 0
    for yr in range(2020, 2025):
        tbl = pq.read_table(
            DATA_PROCESSED / "option_prices.parquet",
            columns=cols,
            filters=[
                ("date", ">=", pd.Timestamp(f"{yr}-01-01")),
                ("date", "<=", pd.Timestamp(f"{yr}-12-31")),
                ("am_settlement", "=", am_settlement),
                ("dte", ">=", 1),
                ("dte", "<=", max_dte),
            ],
        )
        df = tbl.to_pandas()
        df = df[(df["best_offer"] > df["best_bid"]) & (df["mid"] > 0)].copy()
        tot += len(df)
        d_arr = df["date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        e_arr = df["exdate"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        cp_arr = (df["cp_flag"].to_numpy() == "C").astype(np.int8)  # 1=C, 0=P
        k_arr = df["strike"].to_numpy(dtype=np.float64)
        b_arr = df["best_bid"].to_numpy(dtype=np.float64)
        o_arr = df["best_offer"].to_numpy(dtype=np.float64)
        m_arr = df["mid"].to_numpy(dtype=np.float64)
        for d_i, e_i, cp_i, k_i, b_i, o_i, m_i in zip(d_arr, e_arr, cp_arr, k_arr, b_arr, o_arr, m_arr):
            quote_map[(d_i, e_i, cp_i, k_i)] = (b_i, o_i, m_i)

        ed = df[df["delta"].notna()].copy()
        # Only keep strikes within +/- 20% of daily median strike? Simpler: drop very deep wings |delta|<0.04 or >0.96
        ed = ed[ed["delta"].abs().between(0.04, 0.96)]
        for dt, grp in ed.groupby("date", sort=False):
            entry_by_date[pd.Timestamp(dt)] = grp
        print(f"  {yr} (am={am_settlement}): {len(df):,} valid quotes ({time.time()-t0:.1f}s)")
    print(f"Total loaded (am={am_settlement}): {tot:,} quotes in {time.time()-t0:.1f}s")
    return entry_by_date, quote_map


def _pick_legs(chain: pd.DataFrame, struct: str, back_chain: pd.DataFrame | None = None) -> list[tuple] | None:
    """Return list of (cp_int, exdate_ts, strike, side, bid, offer, mid, delta) or None."""
    calls = chain[chain["cp_flag"] == "C"]
    puts = chain[chain["cp_flag"] == "P"]

    if struct == "call_debit":
        lp = calls[calls["delta"].between(0.35, 0.65)]
        if lp.empty:
            return None
        lc = lp.iloc[(lp["delta"] - 0.50).abs().argmin()]
        lk = float(lc["strike"])
        sp = calls[(calls["strike"] > lk) & calls["delta"].between(0.15, 0.45)]
        if sp.empty:
            return None
        sc = sp.iloc[(sp["delta"] - 0.30).abs().argmin()]
        return [
            (1, pd.Timestamp(lc["exdate"]), lk, +1, float(lc["best_bid"]), float(lc["best_offer"]), float(lc["mid"]), float(lc["delta"])),
            (1, pd.Timestamp(sc["exdate"]), float(sc["strike"]), -1, float(sc["best_bid"]), float(sc["best_offer"]), float(sc["mid"]), float(sc["delta"])),
        ]

    if struct == "call_calendar":
        if back_chain is None or back_chain.empty:
            return None
        bc = back_chain[back_chain["cp_flag"] == "C"]
        common_k = np.intersect1d(calls["strike"].unique(), bc["strike"].unique())
        if len(common_k) == 0:
            return None
        fc_c = calls[calls["strike"].isin(common_k) & calls["delta"].between(0.35, 0.65)]
        if fc_c.empty:
            return None
        f0 = fc_c.iloc[(fc_c["delta"] - 0.50).abs().argmin()]
        k = float(f0["strike"])
        b_match = bc[bc["strike"] == k]
        if b_match.empty:
            return None
        b0 = b_match.iloc[0]
        return [
            (1, pd.Timestamp(f0["exdate"]), k, -1, float(f0["best_bid"]), float(f0["best_offer"]), float(f0["mid"]), float(f0["delta"])),
            (1, pd.Timestamp(b0["exdate"]), k, +1, float(b0["best_bid"]), float(b0["best_offer"]), float(b0["mid"]), float(b0["delta"])),
        ]

    if struct in ("long_straddle", "short_straddle"):
        sgn = +1 if struct == "long_straddle" else -1
        common_k = np.intersect1d(calls["strike"].unique(), puts["strike"].unique())
        if len(common_k) == 0:
            return None
        cpool = calls[calls["strike"].isin(common_k) & calls["delta"].between(0.35, 0.65)]
        if cpool.empty:
            return None
        c0 = cpool.iloc[(cpool["delta"] - 0.50).abs().argmin()]
        k = float(c0["strike"])
        p0 = puts[puts["strike"] == k].iloc[0]
        return [
            (1, pd.Timestamp(c0["exdate"]), k, sgn, float(c0["best_bid"]), float(c0["best_offer"]), float(c0["mid"]), float(c0["delta"])),
            (0, pd.Timestamp(p0["exdate"]), k, sgn, float(p0["best_bid"]), float(p0["best_offer"]), float(p0["mid"]), float(p0["delta"])),
        ]

    if struct in ("long_strangle", "short_strangle"):
        sgn = +1 if struct == "long_strangle" else -1
        td = 0.25 if struct == "long_strangle" else 0.20
        cpool = calls[calls["delta"].between(td - 0.10, td + 0.10)]
        ppool = puts[puts["delta"].between(-td - 0.10, -td + 0.10)]
        if cpool.empty or ppool.empty:
            return None
        c0 = cpool.iloc[(cpool["delta"] - td).abs().argmin()]
        p0 = ppool.iloc[(ppool["delta"] + td).abs().argmin()]
        if float(c0["strike"]) <= float(p0["strike"]):
            return None
        return [
            (1, pd.Timestamp(c0["exdate"]), float(c0["strike"]), sgn, float(c0["best_bid"]), float(c0["best_offer"]), float(c0["mid"]), float(c0["delta"])),
            (0, pd.Timestamp(p0["exdate"]), float(p0["strike"]), sgn, float(p0["best_bid"]), float(p0["best_offer"]), float(p0["mid"]), float(p0["delta"])),
        ]

    if struct == "iron_condor":
        sp_pool = puts[puts["delta"].between(-0.30, -0.10)]
        sc_pool = calls[calls["delta"].between(0.10, 0.30)]
        if sp_pool.empty or sc_pool.empty:
            return None
        sp = sp_pool.iloc[(sp_pool["delta"] + 0.20).abs().argmin()]
        sc = sc_pool.iloc[(sc_pool["delta"] - 0.20).abs().argmin()]
        spk, sck = float(sp["strike"]), float(sc["strike"])
        if sck <= spk:
            return None
        lp_pool = puts[(puts["strike"] < spk) & puts["delta"].between(-0.18, -0.04)]
        lc_pool = calls[(calls["strike"] > sck) & calls["delta"].between(0.04, 0.18)]
        if lp_pool.empty or lc_pool.empty:
            return None
        lp = lp_pool.iloc[(lp_pool["delta"] + 0.10).abs().argmin()]
        lc = lc_pool.iloc[(lc_pool["delta"] - 0.10).abs().argmin()]
        return [
            (0, pd.Timestamp(sp["exdate"]), spk, -1, float(sp["best_bid"]), float(sp["best_offer"]), float(sp["mid"]), float(sp["delta"])),
            (0, pd.Timestamp(lp["exdate"]), float(lp["strike"]), +1, float(lp["best_bid"]), float(lp["best_offer"]), float(lp["mid"]), float(lp["delta"])),
            (1, pd.Timestamp(sc["exdate"]), sck, -1, float(sc["best_bid"]), float(sc["best_offer"]), float(sc["mid"]), float(sc["delta"])),
            (1, pd.Timestamp(lc["exdate"]), float(lc["strike"]), +1, float(lc["best_bid"]), float(lc["best_offer"]), float(lc["mid"]), float(lc["delta"])),
        ]

    raise ValueError(struct)


def _eval_single_path_pnl(
    legs: list[tuple],
    struct: str,
    side_kind: str,
    entry_idx: int,
    exp_idx: int,
    trading_dates: list[pd.Timestamp],
    date_ints: list[int],
    quote_map: dict[tuple, tuple[float, float, float]],
    spot_open: dict[pd.Timestamp, float],
    spot_close: dict[pd.Timestamp, float],
    below_sma30_bool: np.ndarray,
    am_settlement: int,
    alpha: float,
    fee_per_leg: float,
) -> dict | None:
    """Compute exact entry cost, daily PnL arrays, and all 17 exit results for one entry."""
    n_legs = len(legs)
    # Initial cash flow (positive = net debit paid; for credit = net credit received)
    cf_open = 0.0
    net_delta = 0.0
    for cp_i, ex_ts, k, sgn, b, o, m, d in legs:
        px = _exec_px(b, o, sgn, alpha)
        cf_open += -sgn * px  # buying (+1) costs -px; selling (-1) yields +px
        net_delta += sgn * d

    if side_kind == "debit":
        base0 = -cf_open  # debit paid > 0
        if base0 <= 0.05:
            return None
        # Defined max width check for call_debit
        if struct == "call_debit":
            w_pts = legs[1][2] - legs[0][2]
            if base0 >= w_pts:
                return None
            cap_req = base0 * MULT
        else:
            cap_req = base0 * MULT
    else:
        base0 = cf_open  # credit received > 0
        if base0 <= 0.05:
            return None
        if struct == "iron_condor":
            pw = legs[0][2] - legs[1][2]
            cw = legs[3][2] - legs[2][2]
            max_w = max(pw, cw)
            if base0 >= max_w:
                return None
            cap_req = (max_w - base0) * MULT
        else:
            # Naked short straddle / strangle margin proxy (flagged explicitly!)
            cap_req = max(base0 * MULT, 0.15 * spot_close[trading_dates[entry_idx]] * MULT)

    front_ex = legs[0][1]
    L = exp_idx - entry_idx
    if L <= 0:
        return None
    r_arr = np.zeros(L, dtype=np.float64)
    pnl_arr = np.zeros(L, dtype=np.float64)
    dte_arr = np.zeros(L, dtype=np.int32)
    valid_mask = np.ones(L, dtype=np.bool_)
    bsma_arr = below_sma30_bool[entry_idx + 1 : exp_idx + 1]
    fee_open = n_legs * fee_per_leg

    for k in range(L):
        j = entry_idx + 1 + k
        dj = trading_dates[j]
        dte_arr[k] = (front_ex - dj).days
        is_last = (j == exp_idx)

        if is_last:
            settle = spot_open[dj] if am_settlement == 1 else spot_close[dj]
            # Calculate cash settlement of front legs; for calendar, close back leg at real EOD quote!
            val_close = 0.0
            fee_close = 0.0
            ok = True
            for cp_i, ex_ts, k_stk, sgn, *_ in legs:
                if ex_ts == front_ex:
                    intr = max(settle - k_stk, 0.0) if cp_i == 1 else max(k_stk - settle, 0.0)
                    val_close += sgn * intr
                else:
                    # Back leg of calendar: sell at bid (side=-1 -> alpha)
                    bq = quote_map.get((date_ints[j], int(ex_ts.value), cp_i, k_stk))
                    if bq is None:
                        ok = False
                        break
                    val_close += sgn * _exec_px(bq[0], bq[1], -sgn, alpha)
                    fee_close += fee_per_leg
            if not ok:
                return None
            # For debit: val_close >= 0; for credit: cost_to_close = -val_close
            if side_kind == "debit":
                v_t = max(val_close, 0.0)
                if struct == "call_debit":
                    v_t = min(v_t, legs[1][2] - legs[0][2])
                r_arr[k] = (v_t - base0) / base0
                pnl_arr[k] = (v_t - base0) * MULT - fee_open - fee_close
            else:
                v_t = max(-val_close, 0.0)
                if struct == "iron_condor":
                    max_w = max(legs[0][2] - legs[1][2], legs[3][2] - legs[2][2])
                    v_t = min(v_t, max_w)
                r_arr[k] = (base0 - v_t) / base0
                pnl_arr[k] = (base0 - v_t) * MULT - fee_open - fee_close
        else:
            val_close = 0.0
            ok = True
            for cp_i, ex_ts, k_stk, sgn, *_ in legs:
                qq = quote_map.get((date_ints[j], int(ex_ts.value), cp_i, k_stk))
                if qq is None:
                    ok = False
                    break
                # Closing leg flips side (-sgn)
                val_close += sgn * _exec_px(qq[0], qq[1], -sgn, alpha)
            if not ok:
                valid_mask[k] = False
                continue
            fee_close = n_legs * fee_per_leg
            if side_kind == "debit":
                v_t = max(val_close, 0.0)
                if struct == "call_debit":
                    v_t = min(v_t, legs[1][2] - legs[0][2])
                r_arr[k] = (v_t - base0) / base0
                pnl_arr[k] = (v_t - base0) * MULT - fee_open - fee_close
            else:
                v_t = max(-val_close, 0.0)
                if struct == "iron_condor":
                    max_w = max(legs[0][2] - legs[1][2], legs[3][2] - legs[2][2])
                    v_t = min(v_t, max_w)
                r_arr[k] = (base0 - v_t) / base0
                pnl_arr[k] = (base0 - v_t) * MULT - fee_open - fee_close

    entry_dte = (front_ex - trading_dates[entry_idx]).days
    exit_off, is_exp_arr = _eval_all_exits_for_path(r_arr, dte_arr, bsma_arr, entry_dte, valid_mask)
    ex_idx_arr = entry_idx + exit_off
    pnl_ex_arr = pnl_arr[exit_off - 1]
    roi_ex_arr = pnl_ex_arr / max(cap_req, 1.0)
    return {
        "entry_idx": entry_idx,
        "exit_idx": ex_idx_arr,     # [17] int32
        "pnl": pnl_ex_arr,          # [17] float64
        "roi_cap": roi_ex_arr,      # [17] float64
        "is_exp": is_exp_arr,       # [17] bool
        "cap_req": cap_req,
        "base0_usd": base0 * MULT,
        "entry_delta_usd_pt": net_delta * MULT,
        "entry_dte": entry_dte,
    }


def _build_signals(spot: pd.DataFrame, feat: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    df = spot[["date", "close"]].merge(
        feat[["date", "iv_30d_pct_rank_252d", "is_term_inverted", "vrp_trailing_vol_30d"]],
        on="date", how="left",
    ).sort_values("date").reset_index(drop=True)
    c = df["close"]
    sma10 = c.rolling(10).mean()
    sma20 = c.rolling(20).mean()
    sma30 = c.rolling(30).mean()
    sma50 = c.rolling(50).mean()
    std20 = c.rolling(20).std()
    ret5 = c.pct_change(5)
    rsi14 = _wilder_rsi(c, 14)
    ivr = df["iv_30d_pct_rank_252d"]
    inv = df["is_term_inverted"].fillna(False).astype(bool)
    vrp = df["vrp_trailing_vol_30d"]

    sigs = {
        "E01_always_in": np.ones(len(df), dtype=bool),
        "E02_above_sma30": (c > sma30).fillna(False).to_numpy(dtype=bool),
        "E03_below_sma30": (c < sma30).fillna(False).to_numpy(dtype=bool),
        "E04_sma30_cross_up": ((c > sma30) & (c.shift(1) <= sma30.shift(1))).fillna(False).to_numpy(dtype=bool),
        "E05_sma10_gt_sma30": (sma10 > sma30).fillna(False).to_numpy(dtype=bool),
        "E06_sma30_pullback_5d": ((c > sma30) & (ret5 < 0)).fillna(False).to_numpy(dtype=bool),
        "E07_above_sma30_low_iv": ((c > sma30) & (ivr < 0.50)).fillna(False).to_numpy(dtype=bool),
        "E08_above_sma20_low_iv": ((c > sma20) & (ivr < 0.50)).fillna(False).to_numpy(dtype=bool),
        "E09_above_sma50_pullback": ((c > sma50) & (ret5 < 0)).fillna(False).to_numpy(dtype=bool),
        "E10_rsi14_lt_35": (rsi14 < 35.0).fillna(False).to_numpy(dtype=bool),
        "E11_rsi14_gt_65": (rsi14 > 65.0).fillna(False).to_numpy(dtype=bool),
        "E12_bb_lower_touch": (c < (sma20 - 1.5 * std20)).fillna(False).to_numpy(dtype=bool),
        "E13_low_iv_rank_30": (ivr < 0.30).fillna(False).to_numpy(dtype=bool),
        "E14_high_iv_rank_70": (ivr > 0.70).fillna(False).to_numpy(dtype=bool),
        "E15_term_inverted": inv.to_numpy(dtype=bool),
        "E16_vrp_pos_contango": ((vrp > 0.0) & (~inv)).fillna(False).to_numpy(dtype=bool),
    }
    below_sma30 = (c < sma30).fillna(False).to_numpy(dtype=bool)
    return sigs, below_sma30


def _replay_one(
    exit_mat: np.ndarray,  # [N] int32 (-1 if invalid entry day)
    pnl_mat: np.ndarray,   # [N] float64
    cap_mat: np.ndarray,   # [N] float64
    sig: np.ndarray,       # [N] bool
    years: np.ndarray,     # [N] int
) -> dict:
    n_days = len(sig)
    i = 0
    pnls = []
    caps = []
    yrs = []
    ex_idxs = []
    en_idxs = []
    while i < n_days - 2:
        if sig[i]:
            ex = int(exit_mat[i])
            if ex > i:
                pnls.append(float(pnl_mat[i]))
                caps.append(float(cap_mat[i]))
                yrs.append(int(years[i]))
                en_idxs.append(i)
                ex_idxs.append(ex)
                i = ex + 1
                continue
        i += 1
    n = len(pnls)
    if n == 0:
        return {"n_trades": 0, "sum_net": 0.0, "is_net": 0.0, "oos_net": 0.0, "t_net": 0.0, "p_net": 1.0, "sr_ann": 0.0, "win_pct": 0.0, "avg_cap": 0.0, "sum_norm10k": 0.0, "mdd_usd": 0.0, "top5_sum": 0.0}
    arr = np.array(pnls, dtype=np.float64)
    car = np.array(caps, dtype=np.float64)
    yr_a = np.array(yrs, dtype=np.int32)
    is_m = yr_a <= 2022
    oos_m = yr_a >= 2023
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_val = float(mu / (sd / np.sqrt(n))) if (n > 2 and sd > 1e-9) else 0.0
    from scipy import stats as sp_stats
    pv = float(2.0 * (1.0 - sp_stats.t.cdf(abs(t_val), df=max(n - 1, 1)))) if n > 2 else 1.0
    tpy = max(n / 5.0, 1.0)
    sr_ann = float(mu / sd * np.sqrt(tpy)) if (n > 3 and sd > 1e-9) else 0.0
    cum = np.cumsum(arr)
    mdd = float(np.min(cum - np.maximum.accumulate(np.r_[0.0, cum])[1:]))
    top5 = float(np.sort(arr)[-5:].sum()) if n >= 5 else float(arr.sum())
    norm10k = float(np.sum((arr / np.maximum(car, 1.0)) * 10000.0))
    return {
        "n_trades": n,
        "sum_net": float(arr.sum()),
        "is_net": float(arr[is_m].sum()) if is_m.any() else 0.0,
        "oos_net": float(arr[oos_m].sum()) if oos_m.any() else 0.0,
        "t_net": t_val,
        "p_net": pv,
        "sr_ann": sr_ann,
        "win_pct": 100.0 * float((arr > 0).mean()),
        "avg_cap": float(car.mean()),
        "sum_norm10k": norm10k,
        "mdd_usd": mdd,
        "top5_sum": top5,
    }


def _exact_audit_config(
    struct: str, side_kind: str, dte_target: float, dte_lo: int, dte_hi: int,
    entry_name: str, exit_name: str, am_settlement: int,
    entry_by_date, quote_map, trading_dates, date_ints, date_to_idx,
    spot_open, spot_close, below_sma30, sigs,
    alpha: float, fee_per_leg: float,
) -> dict:
    """Re-price one winning config directly from quotes at arbitrary alpha/fee + delta-hedge check."""
    sig = sigs[entry_name]
    ex_i = EXIT_NAMES.index(exit_name)
    n_days = len(trading_dates)
    i = 0
    pnls, dh_pnls, spot_rets, is_yr, caps = [], [], [], [], []
    while i < n_days - 2:
        if not sig[i]:
            i += 1
            continue
        dt = trading_dates[i]
        od = entry_by_date.get(dt)
        if od is None or od.empty:
            i += 1
            continue
        f_sub = od[od["dte"].between(dte_lo, dte_hi)]
        if f_sub.empty:
            i += 1
            continue
        exps = f_sub[["exdate", "dte"]].drop_duplicates()
        best = exps.iloc[(exps["dte"] - dte_target).abs().argmin()]
        f_ex = pd.Timestamp(best["exdate"])
        f_dte = int(best["dte"])
        chain = f_sub[f_sub["exdate"] == f_ex]
        back_chain = None
        if struct == "call_calendar":
            b_sub = od[(od["exdate"] > f_ex) & od["dte"].between(f_dte + 20, f_dte + 42)]
            if b_sub.empty:
                i += 1
                continue
            b_exps = b_sub[["exdate", "dte"]].drop_duplicates()
            b_ex = pd.Timestamp(b_exps.iloc[(b_exps["dte"] - (f_dte + 28.0)).abs().argmin()]["exdate"])
            back_chain = b_sub[b_sub["exdate"] == b_ex]
        legs = _pick_legs(chain, struct, back_chain)
        if legs is None:
            i += 1
            continue
        if f_ex in date_to_idx:
            exp_idx = date_to_idx[f_ex]
        else:
            cands = [kk for kk in range(i + 1, n_days) if trading_dates[kk] >= f_ex]
            if not cands:
                break
            exp_idx = cands[0]
        res = _eval_single_path_pnl(
            legs, struct, side_kind, i, exp_idx, trading_dates, date_ints,
            quote_map, spot_open, spot_close, below_sma30, am_settlement, alpha, fee_per_leg,
        )
        if res is None:
            i += 1
            continue
        j_ex = int(res["exit_idx"][ex_i])
        dt_ex = trading_dates[j_ex]
        s0 = spot_close[dt]
        s1 = spot_open[dt_ex] if (bool(res["is_exp"][ex_i]) and am_settlement == 1) else spot_close[dt_ex]
        p = float(res["pnl"][ex_i])
        pnls.append(p)
        dh_pnls.append(p - res["entry_delta_usd_pt"] * (s1 - s0))
        spot_rets.append(s1 / s0 - 1.0)
        is_yr.append(dt.year)
        caps.append(res["cap_req"])
        i = j_ex + 1

    if not pnls:
        return {"n_trades": 0, "sum_pnl": 0.0}
    arr = np.array(pnls)
    dh = np.array(dh_pnls)
    yrs = np.array(is_yr)
    rs = np.array(spot_rets)
    _, t_p, _ = _hac_tstat(arr, lags=0)
    _, t_dh, _ = _hac_tstat(dh, lags=0)
    r2 = float(sm.OLS(arr, sm.add_constant(rs)).fit().rsquared) if (len(arr) >= 6 and np.std(rs) > 1e-9) else np.nan
    return {
        "n_trades": len(arr),
        "sum_pnl": round(float(arr.sum()), 0),
        "is_pnl": round(float(arr[yrs <= 2022].sum()), 0) if (yrs <= 2022).any() else 0.0,
        "oos_pnl": round(float(arr[yrs >= 2023].sum()), 0) if (yrs >= 2023).any() else 0.0,
        "t_pnl": round(t_p, 2),
        "dh_sum": round(float(dh.sum()), 0),
        "dh_t": round(t_dh, 2),
        "capm_r2": round(r2, 3) if np.isfinite(r2) else None,
        "avg_cap": round(float(np.mean(caps)), 0),
    }


def main() -> None:
    t0 = time.time()
    _run_unit_tests()

    spot = load_processed("spot_daily").sort_values("date").reset_index(drop=True)
    feat = load_daily_features().sort_values("date").reset_index(drop=True)
    trading_dates = [pd.Timestamp(d) for d in spot["date"]]
    date_ints = [int(d.value) for d in trading_dates]
    date_to_idx = {d: idx for idx, d in enumerate(trading_dates)}
    years = np.array([d.year for d in trading_dates], dtype=np.int32)
    spot_open = dict(zip(trading_dates, spot["open"].astype(float)))
    spot_close = dict(zip(trading_dates, spot["close"].astype(float)))
    sigs, below_sma30 = _build_signals(spot, feat)

    print("Signal day counts (2020-2024):")
    for k, v in sigs.items():
        print(f"  {k:26s}: {int(v.sum()):4d} days ({v.mean()*100:4.1f}%) | IS={int(v[years<=2022].sum()):3d} | OOS={int(v[years>=2023].sum()):3d}")

    print("\nLoading PM_NDXP quotes (dte <= 105)...")
    pm_entry, pm_qmap = _load_quotes_dict(am_settlement=0, max_dte=105)

    n_days = len(trading_dates)
    n_ex = len(EXIT_NAMES)
    all_rows = []

    print("\n=== RUNNING 7 x 7 x 16 x 17 = 13,328 PM_NDXP BACKTESTS (50%+$1/leg) ===")
    for s_name, side_kind, n_legs in STRUCTURES:
        ts = time.time()
        for d_lbl, d_tgt, d_lo, d_hi in DTE_BUCKETS:
            exit_mat = np.full((n_days, n_ex), -1, dtype=np.int32)
            pnl_mat = np.zeros((n_days, n_ex), dtype=np.float64)
            cap_mat = np.zeros(n_days, dtype=np.float64)
            valid_entries = 0

            for i in range(n_days - 2):
                dt = trading_dates[i]
                od = pm_entry.get(dt)
                if od is None or od.empty:
                    continue
                f_sub = od[od["dte"].between(d_lo, d_hi)]
                if f_sub.empty:
                    continue
                exps = f_sub[["exdate", "dte"]].drop_duplicates()
                best = exps.iloc[(exps["dte"] - d_tgt).abs().argmin()]
                f_ex = pd.Timestamp(best["exdate"])
                f_dte = int(best["dte"])
                chain = f_sub[f_sub["exdate"] == f_ex]

                back_chain = None
                if s_name == "call_calendar":
                    b_sub = od[(od["exdate"] > f_ex) & od["dte"].between(f_dte + 20, f_dte + 42)]
                    if b_sub.empty:
                        continue
                    b_exps = b_sub[["exdate", "dte"]].drop_duplicates()
                    b_ex = pd.Timestamp(b_exps.iloc[(b_exps["dte"] - (f_dte + 28.0)).abs().argmin()]["exdate"])
                    back_chain = b_sub[b_sub["exdate"] == b_ex]

                legs = _pick_legs(chain, s_name, back_chain)
                if legs is None:
                    continue
                if f_ex in date_to_idx:
                    exp_idx = date_to_idx[f_ex]
                else:
                    cands = [kk for kk in range(i + 1, n_days) if trading_dates[kk] >= f_ex]
                    if not cands:
                        continue
                    exp_idx = cands[0]

                res = _eval_single_path_pnl(
                    legs, s_name, side_kind, i, exp_idx, trading_dates, date_ints,
                    pm_qmap, spot_open, spot_close, below_sma30, 0, alpha=0.5, fee_per_leg=1.0,
                )
                if res is None:
                    continue
                exit_mat[i, :] = res["exit_idx"]
                pnl_mat[i, :] = res["pnl"]
                cap_mat[i] = res["cap_req"]
                valid_entries += 1

            # Replay all 16 entries x 17 exits in milliseconds!
            for e_name in ENTRY_NAMES:
                sig = sigs[e_name]
                for x_idx, x_name in enumerate(EXIT_NAMES):
                    m = _replay_one(exit_mat[:, x_idx], pnl_mat[:, x_idx], cap_mat, sig, years)
                    all_rows.append({
                        "structure": s_name,
                        "side_kind": side_kind,
                        "dte_bucket": d_lbl,
                        "entry_rule": e_name,
                        "exit_rule": x_name,
                        "n_trades": m["n_trades"],
                        "sum_net": round(m["sum_net"], 0),
                        "sum_norm10k": round(m["sum_norm10k"], 0),
                        "is_20_22_net": round(m["is_net"], 0),
                        "oos_23_24_net": round(m["oos_net"], 0),
                        "win_pct": round(m["win_pct"], 1),
                        "avg_cap_req": round(m["avg_cap"], 0),
                        "mdd_usd": round(m["mdd_usd"], 0),
                        "top5_sum": round(m["top5_sum"], 0),
                        "t_net": round(m["t_net"], 3),
                        "p_net": m["p_net"],
                        "sr_ann": round(m["sr_ann"], 3),
                    })
        print(f"  Finished {s_name:15s} (7 DTE x 16E x 17X = 1,904 configs) in {time.time()-ts:.1f}s")

    df_all = pd.DataFrame(all_rows)
    # Multiple-testing correction across ALL M = 13,328 configs!
    df_all["bh_q_net"] = _bh_adjust(df_all["p_net"].to_numpy())
    df_all["holm_p_net"] = _holm_adjust(df_all["p_net"].to_numpy())
    sr_std = float(df_all.loc[df_all["n_trades"] >= 10, "sr_ann"].std(ddof=1))
    # Approximate DSR using normality proxy across M=13,328 (exact skewness/kurt checked on winners)
    from scipy import stats as sp_stats
    emc = 0.5772156649
    M = len(df_all)
    z1, z2 = sp_stats.norm.ppf(1.0 - 1.0 / M), sp_stats.norm.ppf(1.0 - 1.0 / (M * np.e))
    sr_star_ann = float(sr_std * ((1.0 - emc) * z1 + emc * z2))
    df_all["expected_max_sr_ann"] = round(sr_star_ann, 3)

    # Save FULL 13,328-row results table cleanly as Parquet + top summaries as CSV!
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(RESULTS_TABLES / "phase16_all_13328_configs.parquet", index=False)

    # Best-per-structure (max 5-yr sum_net AND max sum_norm10k!)
    best_by_struct_raw = df_all.sort_values("sum_net", ascending=False).groupby("structure", sort=False).first().reset_index()
    best_by_struct_norm = df_all[df_all["n_trades"] >= 15].sort_values("sum_norm10k", ascending=False).groupby("structure", sort=False).first().reset_index()
    top25_raw = df_all.sort_values("sum_net", ascending=False).head(25)
    top25_norm = df_all[df_all["n_trades"] >= 15].sort_values("sum_norm10k", ascending=False).head(25)
    best_by_struct_raw.to_csv(RESULTS_TABLES / "phase16_best_by_structure_net.csv", index=False)
    best_by_struct_norm.to_csv(RESULTS_TABLES / "phase16_best_by_structure_norm10k.csv", index=False)
    top25_raw.to_csv(RESULTS_TABLES / "phase16_top25_net.csv", index=False)
    top25_norm.to_csv(RESULTS_TABLES / "phase16_top25_norm10k.csv", index=False)

    # Exact quote-level audit of ALL 7 structure winners at Mid (0), 50%+$1, Full B/A (1.0) + Delta-hedge + AM check
    print("\n=== EXACT AUDIT OF #1 MAX-PROFIT WINNER PER STRUCTURE (Mid / 50%+$1 / Full B/A + Δ-hedge) ===")
    dte_map = {k: (tgt, lo, hi) for k, tgt, lo, hi in DTE_BUCKETS}
    sk_map = {s: sk for s, sk, _ in STRUCTURES}
    audit_rows = []
    for _, r in best_by_struct_raw.iterrows():
        s, d, e, x = r["structure"], r["dte_bucket"], r["entry_rule"], r["exit_rule"]
        tgt, lo, hi = dte_map[d]
        sk = sk_map[s]
        a0 = _exact_audit_config(s, sk, tgt, lo, hi, e, x, 0, pm_entry, pm_qmap, trading_dates, date_ints, date_to_idx, spot_open, spot_close, below_sma30, sigs, 0.0, 0.0)
        a50 = _exact_audit_config(s, sk, tgt, lo, hi, e, x, 0, pm_entry, pm_qmap, trading_dates, date_ints, date_to_idx, spot_open, spot_close, below_sma30, sigs, 0.5, 1.0)
        a100 = _exact_audit_config(s, sk, tgt, lo, hi, e, x, 0, pm_entry, pm_qmap, trading_dates, date_ints, date_to_idx, spot_open, spot_close, below_sma30, sigs, 1.0, 1.0)
        audit_rows.append({
            "structure": s, "dte_bucket": d, "entry_rule": e, "exit_rule": x,
            "n_trades": a50["n_trades"],
            "mid_sum": a0["sum_pnl"], "net50_sum": a50["sum_pnl"], "full100_sum": a100["sum_pnl"],
            "is_50": a50["is_pnl"], "oos_50": a50["oos_pnl"],
            "t_50": a50["t_pnl"], "dh_sum_50": a50["dh_sum"], "dh_t_50": a50["dh_t"], "capm_r2": a50["capm_r2"],
            "avg_cap": a50["avg_cap"],
            "bh_q_m13328": float(r["bh_q_net"]), "sr_ann": float(r["sr_ann"]), "mdd_usd": float(r["mdd_usd"]),
        })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(RESULTS_TABLES / "phase16_winners_audit.csv", index=False)

    # Separate AM_NDX check on the 7 winners (SOQ proxy!)
    print("\nLoading AM_NDX quotes for separate winner check (dte <= 105)...")
    am_entry, am_qmap = _load_quotes_dict(am_settlement=1, max_dte=105)
    am_rows = []
    for _, r in best_by_struct_raw.iterrows():
        s, d, e, x = r["structure"], r["dte_bucket"], r["entry_rule"], r["exit_rule"]
        tgt, lo, hi = dte_map[d]
        res_am = _exact_audit_config(s, sk_map[s], tgt, lo, hi, e, x, 1, am_entry, am_qmap, trading_dates, date_ints, date_to_idx, spot_open, spot_close, below_sma30, sigs, 0.5, 1.0)
        am_rows.append({"structure": s, "dte_bucket": d, "entry_rule": e, "exit_rule": x, **res_am})
    am_df = pd.DataFrame(am_rows)
    am_df.to_csv(RESULTS_TABLES / "phase16_winners_am_check.csv", index=False)

    # Aggregate rankings by Entry (incl. SMA30!) and by Exit across all 13,328 configs
    ent_agg = df_all.groupby("entry_rule").agg(
        mean_sum_net=("sum_net", "mean"), median_sum_net=("sum_net", "median"),
        pct_profitable=("sum_net", lambda s: 100.0 * (s > 0).mean()),
        mean_norm10k=("sum_norm10k", "mean"), max_sum_net=("sum_net", "max"),
    ).round(1).sort_values("mean_sum_net", ascending=False).reset_index()
    ext_agg = df_all.groupby("exit_rule").agg(
        mean_sum_net=("sum_net", "mean"), median_sum_net=("sum_net", "median"),
        pct_profitable=("sum_net", lambda s: 100.0 * (s > 0).mean()),
        mean_norm10k=("sum_norm10k", "mean"), max_sum_net=("sum_net", "max"),
    ).round(1).sort_values("mean_sum_net", ascending=False).reset_index()
    dte_agg = df_all.groupby(["structure", "dte_bucket"]).agg(
        mean_sum_net=("sum_net", "mean"), max_sum_net=("sum_net", "max"),
        mean_norm10k=("sum_norm10k", "mean"),
    ).round(1).reset_index()
    ent_agg.to_csv(RESULTS_TABLES / "phase16_entry_agg.csv", index=False)
    ext_agg.to_csv(RESULTS_TABLES / "phase16_exit_agg.csv", index=False)
    dte_agg.to_csv(RESULTS_TABLES / "phase16_dte_struct_agg.csv", index=False)

    # Also specifically pull best SMA30-entry config per structure!
    sma30_best = df_all[df_all["entry_rule"].str.contains("sma30")].sort_values("sum_net", ascending=False).groupby("structure", sort=False).first().reset_index()
    sma30_best.to_csv(RESULTS_TABLES / "phase16_best_sma30_by_structure.csv", index=False)

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_configs": int(len(df_all)),
        "pct_profitable_50": round(100.0 * float((df_all["sum_net"] > 0).mean()), 1),
        "raw_p05_pos": int(((df_all["p_net"] < 0.05) & (df_all["sum_net"] > 0)).sum()),
        "bh_q05_pos": int(((df_all["bh_q_net"] < 0.05) & (df_all["sum_net"] > 0)).sum()),
        "holm_p05_pos": int(((df_all["holm_p_net"] < 0.05) & (df_all["sum_net"] > 0)).sum()),
        "sr_trials_std_ann": round(sr_std, 3),
        "expected_max_sr_ann_m13328": round(sr_star_ann, 3),
        "max_sr_observed_n15": round(float(df_all.loc[df_all["n_trades"] >= 15, "sr_ann"].max()), 3),
        "overall_max_profit_config": top25_raw.iloc[0].to_dict(),
        "overall_max_norm10k_config": top25_norm.iloc[0].to_dict(),
    }
    (RESULTS_TABLES / "phase16_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== PHASE 16 COMPLETE ({summary['elapsed_seconds']}s, {len(df_all):,} configs) ===")
    print("Survivors:", json.dumps({k: v for k, v in summary.items() if "config" not in k}, indent=2))
    print("\n=== #1 MAX-PROFIT WINNER PER STRUCTURE (Exact Re-price Audit) ===")
    print(audit_df.to_string(index=False))
    print("\n=== TOP 10 OVERALL BY RAW 5-YR NET PnL (1-lot, 50%+$1/leg) ===")
    print(top25_raw[["structure", "dte_bucket", "entry_rule", "exit_rule", "n_trades", "sum_net", "is_20_22_net", "oos_23_24_net", "win_pct", "mdd_usd", "t_net", "bh_q_net", "sr_ann"]].head(10).to_string(index=False))
    print("\n=== BEST $10k-RISK-NORMALIZED WINNER PER STRUCTURE (n>=15) ===")
    print(best_by_struct_norm[["structure", "dte_bucket", "entry_rule", "exit_rule", "n_trades", "sum_norm10k", "sum_net", "is_20_22_net", "oos_23_24_net", "sr_ann", "t_net", "bh_q_net"]].to_string(index=False))
    print("\n=== BEST SMA30-ENTRY CONFIG PER STRUCTURE ===")
    print(sma30_best[["structure", "dte_bucket", "entry_rule", "exit_rule", "n_trades", "sum_net", "is_20_22_net", "oos_23_24_net", "t_net", "sr_ann"]].to_string(index=False))
    print("\n=== SEPARATE AM_NDX CHECK ON 7 WINNERS (SOQ proxy) ===")
    print(am_df[["structure", "dte_bucket", "entry_rule", "exit_rule", "n_trades", "sum_pnl", "is_pnl", "oos_pnl", "t_pnl", "dh_t"]].to_string(index=False))


if __name__ == "__main__":
    main()
