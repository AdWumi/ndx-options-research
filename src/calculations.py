"""Quantitative calculations for NDX options, curves, and volatility analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm


def interpolate_zero_rate(
    days_grid: np.ndarray,
    log_df_grid: np.ndarray,
    target_days: np.ndarray | float,
) -> np.ndarray:
    """Interpolate continuously compounded zero rates in log-discount-factor space.

    Linearly interpolating log D(t, T) = -r(T) * T preserves piecewise-constant
    forward rates and avoids artificial oscillations across the 2021-12-08 grid break.
    Endpoints are extrapolated flat in zero rate.
    """
    days_arr = np.asarray(days_grid, dtype=float)
    ldf_arr = np.asarray(log_df_grid, dtype=float)
    r_arr = -ldf_arr / (days_arr / 365.0)
    t_days = np.asarray(target_days, dtype=float)

    ldf_interp = np.interp(t_days, days_arr, ldf_arr)
    t_years = np.maximum(t_days / 365.0, 1e-8)
    r_interp = -ldf_interp / t_years

    # Flat zero-rate extrapolation outside observed tenor range.
    r_interp = np.where(t_days < days_arr[0], r_arr[0], r_interp)
    r_interp = np.where(t_days > days_arr[-1], r_arr[-1], r_interp)
    return r_interp


def attach_zero_rates(
    options_df: pd.DataFrame,
    zero_curve_df: pd.DataFrame,
    am_offset_days: float = 0.5,
) -> pd.DataFrame:
    """Attach settlement-adjusted t_years, interpolated r, and discount factor df."""
    out = options_df.copy()
    eff_days = out["dte"].astype(float) - np.where(
        out["am_settlement"] == 1, am_offset_days, 0.0
    )
    eff_days = np.maximum(eff_days, 1e-4)
    out["t_years"] = eff_days / 365.0

    curves = {
        dt: (g["days"].to_numpy(), g["log_df"].to_numpy())
        for dt, g in zero_curve_df.sort_values(["date", "days"]).groupby("date")
    }

    r_out = np.full(len(out), np.nan, dtype=float)
    for dt, idx in out.groupby("date").groups.items():
        if dt in curves:
            d_grid, ldf_grid = curves[dt]
            pos = out.index.get_indexer(idx)
            r_out[pos] = interpolate_zero_rate(d_grid, ldf_grid, eff_days.iloc[pos])

    out["r_interp"] = r_out
    out["discount_factor"] = np.exp(-out["r_interp"] * out["t_years"])
    return out


def compute_implied_forward_curve(
    spot_df: pd.DataFrame,
    dividend_df: pd.DataFrame,
    zero_curve_df: pd.DataFrame,
    forward_curve_df: pd.DataFrame,
    am_offset_days: float = 0.5,
) -> pd.DataFrame:
    """Reconcile OptionMetrics ForwardPrice against F_curve = S * exp((r - q) * T)."""
    out = forward_curve_df.merge(
        spot_df[["date", "close"]].rename(columns={"close": "spot"}),
        on="date",
        how="left",
    ).merge(
        dividend_df[["date", "q", "is_zero_clamped"]],
        on="date",
        how="left",
    )
    out = attach_zero_rates(out, zero_curve_df, am_offset_days=am_offset_days)
    out["f_curve"] = out["spot"] * np.exp((out["r_interp"] - out["q"]) * out["t_years"])
    out["basis_pts"] = out["forward_price"] - out["f_curve"]
    out["basis_bps"] = 1e4 * out["basis_pts"] / out["spot"]
    return out


def estimate_pcp_forward(
    chain_df: pd.DataFrame,
    n_atm: int = 10,
) -> pd.DataFrame:
    """Estimate put-call parity forward per (date, exdate, am_settlement) slice.

    Expects columns: date, exdate, am_settlement, strike, cp_flag, mid,
    best_bid, best_offer, discount_factor, forward_price.
    """
    valid = chain_df[(chain_df["best_bid"] > 0) & (chain_df["best_offer"] > chain_df["best_bid"])]
    calls = valid[valid["cp_flag"] == "C"][
        ["date", "exdate", "am_settlement", "strike", "mid", "discount_factor", "forward_price"]
    ].rename(columns={"mid": "c_mid"})
    puts = valid[valid["cp_flag"] == "P"][
        ["date", "exdate", "am_settlement", "strike", "mid"]
    ].rename(columns={"mid": "p_mid"})

    pairs = calls.merge(puts, on=["date", "exdate", "am_settlement", "strike"], how="inner")
    if pairs.empty:
        return pd.DataFrame(
            columns=["date", "exdate", "am_settlement", "n_pairs", "f_pcp", "forward_price", "pcp_diff_pts"]
        )

    pairs["f_pcp_k"] = pairs["strike"] + (pairs["c_mid"] - pairs["p_mid"]) / pairs["discount_factor"]
    pairs["abs_dist"] = (pairs["strike"] - pairs["forward_price"]).abs()

    rows = []
    for key, g in pairs.groupby(["date", "exdate", "am_settlement"]):
        near = g.nsmallest(n_atm, "abs_dist")
        f_pcp = float(near["f_pcp_k"].median())
        f_om = float(near["forward_price"].iloc[0])
        rows.append(
            {
                "date": key[0],
                "exdate": key[1],
                "am_settlement": key[2],
                "n_pairs": int(len(g)),
                "f_pcp": f_pcp,
                "forward_price": f_om,
                "pcp_diff_pts": f_pcp - f_om,
            }
        )
    return pd.DataFrame(rows)


def execution_price(
    best_bid: np.ndarray | float,
    best_offer: np.ndarray | float,
    side: str,
) -> np.ndarray | float:
    """Return conservative simulated fill price using original bid/ask quotes.

    Research convention (Phase 4): buy at the ask (`best_offer`), sell at the bid (`best_bid`).
    """
    s = side.lower().strip()
    if s in {"buy", "long", "b", "open_long", "cover"}:
        return best_offer
    if s in {"sell", "short", "s", "open_short", "close_long"}:
        return best_bid
    raise ValueError(f"Unknown trade side {side!r}; expected 'buy' or 'sell'.")


def black76_price(
    forward: np.ndarray | float,
    strike: np.ndarray | float,
    t_years: np.ndarray | float,
    sigma: np.ndarray | float,
    discount_factor: np.ndarray | float,
    cp_flag: np.ndarray | str,
) -> np.ndarray:
    """Vectorized Black-76 European option price."""
    F = np.asarray(forward, dtype=float)
    K = np.asarray(strike, dtype=float)
    T = np.maximum(np.asarray(t_years, dtype=float), 1e-10)
    vol = np.maximum(np.asarray(sigma, dtype=float), 1e-10)
    df = np.asarray(discount_factor, dtype=float)
    is_call = np.asarray(cp_flag) == "C"

    sqrt_t = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * vol**2 * T) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    call = df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return np.where(is_call, call, put)


def compute_realized_vol_estimators(
    spot_df: pd.DataFrame,
    windows: tuple[int, ...] = (21, 63, 252),
    annualization: float = 252.0,
) -> pd.DataFrame:
    """Compute Close-to-Close, Parkinson, Garman-Klass, and Yang-Zhang realized vols."""
    s = spot_df.sort_values("date").copy()
    o = s["open"]
    h = s["high"]
    l = s["low"]
    c = s["close"]
    c_prev = c.shift(1)

    log_oc = np.log(o / c_prev)
    log_cc = np.log(c / c_prev)
    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    log_ho = np.log(h / o)
    log_lo = np.log(l / o)
    log_hc = np.log(h / c)
    log_lc = np.log(l / c)

    pk_var = (log_hl**2) / (4.0 * np.log(2.0))
    gk_var = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
    rs_var = log_ho * log_hc + log_lo * log_lc

    out = pd.DataFrame({"date": s["date"], "close": c, "log_return": log_cc})
    for w in windows:
        k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0))
        yz_var = (
            log_oc.rolling(w).var(ddof=1)
            + k * log_co.rolling(w).var(ddof=1)
            + (1.0 - k) * rs_var.rolling(w).mean()
        )
        out[f"rv_cc_{w}d"] = np.sqrt(annualization * log_cc.rolling(w).var(ddof=1))
        out[f"rv_pk_{w}d"] = np.sqrt(annualization * pk_var.rolling(w).mean())
        out[f"rv_gk_{w}d"] = np.sqrt(annualization * np.maximum(gk_var.rolling(w).mean(), 0.0))
        out[f"rv_yz_{w}d"] = np.sqrt(annualization * np.maximum(yz_var, 0.0))
    return out


def compute_vrp_series(
    spot_df: pd.DataFrame,
    vol_surface_df: pd.DataFrame,
    tenor_days: int = 30,
    rv_window: int = 21,
) -> pd.DataFrame:
    """Compute ATM implied vol vs trailing and forward realized vol (VRP).

    Note: `rv_fwd` looks ahead over the next `rv_window` trading days and is
    strictly for ex-post evaluation — never use it as a live trading feature.
    """
    atm = (
        vol_surface_df[
            (vol_surface_df["days"] == tenor_days)
            & (vol_surface_df["delta"].abs() == 50)
            & (~vol_surface_df["is_null_iv"])
        ]
        .groupby("date")["impl_volatility"]
        .mean()
        .rename(f"atm_iv_{tenor_days}d")
        .reset_index()
    )
    rv = compute_realized_vol_estimators(spot_df, windows=(rv_window,))
    out = rv[["date", "close", f"rv_cc_{rv_window}d", f"rv_yz_{rv_window}d"]].merge(
        atm, on="date", how="inner"
    )
    out[f"rv_fwd_cc_{rv_window}d"] = out[f"rv_cc_{rv_window}d"].shift(-rv_window)
    out["vrp_trailing_vol"] = out[f"atm_iv_{tenor_days}d"] - out[f"rv_cc_{rv_window}d"]
    out["vrp_expost_vol"] = out[f"atm_iv_{tenor_days}d"] - out[f"rv_fwd_cc_{rv_window}d"]
    out["vrp_expost_var"] = (
        out[f"atm_iv_{tenor_days}d"] ** 2 - out[f"rv_fwd_cc_{rv_window}d"] ** 2
    )
    return out


def svi_total_variance(
    k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float
) -> np.ndarray:
    """Gatheral raw SVI total implied variance w(k) = sigma_imp^2 * T."""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def fit_raw_svi_slice(
    k: np.ndarray,
    total_var: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Fit raw SVI parameters to a single expiry slice in (k, w) coordinates."""
    k = np.asarray(k, dtype=float)
    w = np.asarray(total_var, dtype=float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    wt = wt / np.maximum(np.mean(wt), 1e-12)

    w_min = float(np.min(w))
    x0 = np.array([max(w_min * 0.5, 1e-5), 0.1, -0.5, 0.0, 0.1], dtype=float)
    lb = np.array([-0.5, 1e-5, -0.999, -2.0, 1e-4], dtype=float)
    ub = np.array([float(np.max(w)) + 0.1, 5.0, 0.999, 2.0, 5.0], dtype=float)

    def residuals(params: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = params
        return np.sqrt(wt) * (svi_total_variance(k, a, b, rho, m, sigma) - w)

    res = least_squares(residuals, x0=x0, bounds=(lb, ub), method="trf")
    a, b, rho, m, sigma = res.x
    w_hat = svi_total_variance(k, a, b, rho, m, sigma)
    return {
        "a": float(a),
        "b": float(b),
        "rho": float(rho),
        "m": float(m),
        "sigma": float(sigma),
        "rmse_w": float(np.sqrt(np.mean((w_hat - w) ** 2))),
        "success": float(bool(res.success)),
    }
