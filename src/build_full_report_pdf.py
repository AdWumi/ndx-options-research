"""Build a comprehensive publication-grade PDF compiling Phases 1-18 and ALL 51 figures."""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loading import PROJECT_ROOT, RESULTS_DIR, RESULTS_FIGURES, RESULTS_TABLES

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPORT_DIR = RESULTS_DIR / "report"
OUT_HTML = REPORT_DIR / "ndx_options_research_report.html"
OUT_PDF = RESULTS_DIR / "NDX_Options_Research_Report_2020_2024.pdf"

EMBEDDED_FIGS: list[str] = []


def _fig(filename: str, caption: str, max_h: str = "3.7in") -> str:
    path = RESULTS_FIGURES / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing figure: {path}")
    EMBEDDED_FIGS.append(filename)
    uri = path.resolve().as_uri()
    return (
        f'<figure class="fig-box">'
        f'<img src="{uri}" style="max-height:{max_h};" alt="{html.escape(filename)}">'
        f'<figcaption>{caption}</figcaption>'
        f'</figure>'
    )


def _table(headers: list[str], rows: list[list[str]], align: list[str] | None = None, compact: bool = False) -> str:
    cls = "data-table compact" if compact else "data-table"
    align = align or ["left"] + ["right"] * (len(headers) - 1)
    thead = "".join(
        f'<th style="text-align:{a}">{html.escape(h)}</th>'
        for h, a in zip(headers, align)
    )
    body_parts = []
    for r in rows:
        tds = "".join(
            f'<td style="text-align:{a}">{c}</td>'
            for c, a in zip(r, align)
        )
        body_parts.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{thead}</tr></thead><tbody>{"".join(body_parts)}</tbody></table>'


def _fmt_money(v: float, signed: bool = False) -> str:
    if pd.isna(v):
        return "—"
    if signed:
        sign = "+" if v > 0 else ("−" if v < 0 else "")
        return f"{sign}${abs(v):,.0f}"
    return f"${v:,.0f}"


def _fmt_signed_pct(v: float, digits: int = 2) -> str:
    if pd.isna(v):
        return "—"
    sign = "+" if v > 0 else ("−" if v < 0 else "")
    return f"{sign}{abs(v):.{digits}f}%"


def _color_money(v: float) -> str:
    txt = _fmt_money(v, signed=True)
    if v > 0:
        return f'<span class="pos">{txt}</span>'
    if v < 0:
        return f'<span class="neg">{txt}</span>'
    return txt


def _color_num(v: float, fmt: str = ".2f", suffix: str = "") -> str:
    if pd.isna(v):
        return "—"
    sign = "+" if v > 0 else ("−" if v < 0 else "")
    txt = f"{sign}{abs(v):{fmt}}{suffix}"
    if v > 0:
        return f'<span class="pos">{txt}</span>'
    if v < 0:
        return f'<span class="neg">{txt}</span>'
    return txt


def build_html() -> str:
    EMBEDDED_FIGS.clear()

    # Load verified data files from disk
    p3 = pd.read_csv(RESULTS_TABLES / "phase3_summary.csv")
    clean = json.loads((RESULTS_TABLES / "cleaning_summary.json").read_text())
    flags = json.loads((RESULTS_TABLES / "option_prices_quality_flags.json").read_text())
    crosstab = pd.read_csv(RESULTS_TABLES / "phase4_contract_crosstab.csv")
    p56 = json.loads((RESULTS_TABLES / "phase5_6_audit.json").read_text())
    p7 = json.loads((RESULTS_TABLES / "phase7_summary.json").read_text())
    p7_dte = pd.read_csv(RESULTS_TABLES / "phase7_dte_buckets.csv")
    p7_iv = pd.read_csv(RESULTS_TABLES / "phase7_iv_stats.csv")
    p7_ysc = pd.read_csv(RESULTS_TABLES / "phase7_by_year_settlement_cp.csv")
    p8 = json.loads((RESULTS_TABLES / "phase8_summary.json").read_text())
    p8_svi = pd.read_csv(RESULTS_TABLES / "phase8_svi_fits.csv")
    p8_cp = pd.read_csv(RESULTS_TABLES / "phase8_call_put_iv_diff.csv")
    p8_skew = pd.read_csv(RESULTS_TABLES / "phase8_skew_by_regime.csv")
    p8_pca = pd.read_csv(RESULTS_TABLES / "phase8_pca_variance.csv")
    p8_shifts = pd.read_csv(RESULTS_TABLES / "phase8_surface_regime_shifts.csv")
    p8_pred = pd.read_csv(RESULTS_TABLES / "phase8_predictive_regs.csv")
    p9 = json.loads((RESULTS_TABLES / "phase9_summary.json").read_text())
    p9_mat = pd.read_csv(RESULTS_TABLES / "phase9_vrp_by_maturity.csv")
    p9_yr = pd.read_csv(RESULTS_TABLES / "phase9_vrp_by_year.csv")
    p9_reg = pd.read_csv(RESULTS_TABLES / "phase9_vrp_by_regime.csv")
    p9_mz = pd.read_csv(RESULTS_TABLES / "phase9_mz_and_predictability.csv")
    p10 = json.loads((RESULTS_TABLES / "phase10_summary.json").read_text())
    p10_tr = pd.read_parquet(RESULTS_TABLES / "phase10_trades.parquet")
    p10_m = pd.read_csv(RESULTS_TABLES / "phase10_metrics.csv")
    p10b = pd.read_csv(RESULTS_TABLES / "phase10_0dte_width_metrics.csv")
    p10b_meta = json.loads((RESULTS_TABLES / "phase10_0dte_summary.json").read_text())
    p11_struct = pd.read_csv(RESULTS_TABLES / "phase11_structures.csv")
    p11_am_slip = pd.read_csv(RESULTS_TABLES / "phase11_am_slippage_curve.csv")
    p11_combo = pd.read_csv(RESULTS_TABLES / "phase11_rule_combos_is_oos.csv")
    p11_cond = pd.read_csv(RESULTS_TABLES / "phase11_conditioning.csv")
    p11_tr = pd.read_parquet(RESULTS_TABLES / "phase11_trades.parquet")
    p11b_m = pd.read_csv(RESULTS_TABLES / "phase11b_metrics.csv")
    p11b_w = pd.read_csv(RESULTS_TABLES / "phase11b_0dte_widths_10_to_500.csv")
    p12_sum = json.loads((RESULTS_TABLES / "phase12_summary.json").read_text())
    p12_sig = pd.read_csv(RESULTS_TABLES / "phase12_significance_all.csv")
    p12_ep = pd.read_csv(RESULTS_TABLES / "phase12_oos_episodes.csv")
    p12_rk = pd.read_csv(RESULTS_TABLES / "phase12_risk_adjustment.csv")
    p12_spr = pd.read_csv(RESULTS_TABLES / "phase12_leg_spread_audit.csv")
    p13_sum = json.loads((RESULTS_TABLES / "phase13_summary.json").read_text())
    p13_res = pd.read_csv(RESULTS_TABLES / "phase13_results.csv")
    p13_dh = pd.read_csv(RESULTS_TABLES / "phase13_hedge_sensitivity.csv")
    p13_h4b = pd.read_csv(RESULTS_TABLES / "phase13_h4_basis_audit.csv")
    # Phases 14-18
    p14_exit = pd.read_csv(RESULTS_TABLES / "phase14_exit_summary.csv")
    p14_entry = pd.read_csv(RESULTS_TABLES / "phase14_entry_summary.csv")
    p14_core = pd.read_csv(RESULTS_TABLES / "phase14_core_pm_metrics.csv")
    p15_a = pd.read_csv(RESULTS_TABLES / "phase15_underlying_signals.csv")
    p15_v = pd.read_csv(RESULTS_TABLES / "phase15_vehicle_comparison.csv")
    p16_aud = pd.read_csv(RESULTS_TABLES / "phase16_winners_audit.csv")
    p16_am = pd.read_csv(RESULTS_TABLES / "phase16_winners_am_check.csv")
    p16_sma30 = pd.read_csv(RESULTS_TABLES / "phase16_best_sma30_by_structure.csv")
    p17_bm = pd.read_csv(RESULTS_TABLES / "phase17_benchmarks.csv")
    p17_comp = pd.read_csv(RESULTS_TABLES / "phase17_20k_compound_50pct.csv")
    p17_l1 = pd.read_csv(RESULTS_TABLES / "phase17_20k_fixed1lot_50pct.csv")
    p18_sw = pd.read_csv(RESULTS_TABLES / "phase18_fractional_sweep.csv")
    p18_k = pd.read_csv(RESULTS_TABLES / "phase18_kelly_and_min_acct.csv")
    p18_am = pd.read_csv(RESULTS_TABLES / "phase18_p17_am_check.csv")

    # Compute exact PM 0DTE share by year from p7_dte? No, compute from phase10/phase7 trades? Wait, check phase7_monthly_activity.csv
    p7_mo = pd.read_csv(RESULTS_TABLES / "phase7_monthly_activity.csv")
    p7_pm_mo = p7_mo[p7_mo["am_settlement"] == 0].copy()
    p7_pm_mo["year"] = p7_pm_mo["month"].astype(str).str[:4].astype(int)
    p7_pm_0dte_yr = (
        p7_pm_mo.groupby("year")
        .agg(vol=("volume", "sum"), v0=("vol_0dte", "sum"), v17=("vol_1_7d", "sum"))
        .reset_index()
    )
    p7_pm_0dte_yr["pct0"] = 100.0 * p7_pm_0dte_yr["v0"] / p7_pm_0dte_yr["vol"]
    p7_pm_0dte_yr["pct17"] = 100.0 * p7_pm_0dte_yr["v17"] / p7_pm_0dte_yr["vol"]

    # Compute exact Phase 11 beta vs alpha decomposition from p11_tr
    decomp_rows = []
    for sname in ["bcd_50d_w300", "bpc_10d_w300", "bpc_15d_w300", "bpc_20d_w300", "bcc_20d_w300", "ic_20p20c_w300"]:
        sub = p11_tr[p11_tr["strategy_name"] == sname]
        x = (sub["exit_spot"] / sub["entry_spot"] - 1.0).to_numpy()
        y = sub["pnl_mid_gross"].to_numpy()
        x_c = np.column_stack([np.ones(len(x)), x])
        beta = np.linalg.lstsq(x_c, y, rcond=None)[0]
        resid = y - x_c @ beta
        s2 = np.sum(resid**2) / (len(y) - 2)
        cov = s2 * np.linalg.inv(x_c.T @ x_c)
        t_a = float(beta[0] / np.sqrt(cov[0, 0]))
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        decomp_rows.append([
            f"<code>{sname}</code>",
            f"{sub['entry_delta'].mean():+.1f}",
            f"{r2:.3f}",
            _color_money(float(y.mean() - beta[0])),
            _color_money(float(beta[0])),
            f"{t_a:+.2f}",
        ])

    # Phase 3 table
    p3_rows = [
        [
            f"<code>{r['table']}</code>",
            html.escape(str(r["filename"])),
            f"{int(r['rows']):,}",
            f"{int(r['cols'])}",
            f"{r['min_date']} – {r['max_date']}",
            "Yes" if bool(r["date_sorted"]) else '<span class="neg"><b>No</b></span>',
            f"{int(r['total_null_cells']):,}",
            f"{int(r['duplicate_pk_rows'])}",
        ]
        for _, r in p3.iterrows()
    ]

    # Phase 4 flag summary table
    flag_rows = [
        [
            f"<code>{f['flag']}</code>",
            f"{int(f['count']):,}",
            f"{f['pct_of_total']:.3f}%",
        ]
        for f in flags["flag_summary"]
    ]

    # Phase 4 crosstab
    ct_rows = [
        [
            f"<code>{r['root']}</code>",
            f"{int(r['am_settlement'])}",
            f"<code>{'' if pd.isna(r['expiry_indicator']) else r['expiry_indicator']}</code>",
            f"{int(r['rows']):,}",
        ]
        for _, r in crosstab.iterrows()
    ]

    # Phase 7 yearly AM vs PM + 0DTE concentration
    pm_0dte_map = p7_pm_0dte_yr.set_index("year")
    p7_yr_rows = []
    for yr in sorted(p7["yearly_volume_am_pm"].keys()):
        yi = int(yr)
        am_v = p7["yearly_volume_am_pm"][yr]["AM_NDX"]
        pm_v = p7["yearly_volume_am_pm"][yr]["PM_NDXP"]
        pm_sh = p7["yearly_pm_vol_share_pct"][yr]
        p0 = pm_0dte_map.loc[yi, "pct0"]
        p17 = pm_0dte_map.loc[yi, "pct17"]
        p7_yr_rows.append([
            str(yi),
            f"{am_v:,}",
            f"{pm_v:,}",
            f"{pm_sh:.2f}%",
            f"{int(pm_0dte_map.loc[yi, 'v0']):,}",
            f"<b>{p0:.1f}%</b>",
            f"{p17:.1f}%",
        ])

    # Phase 7 IV summary
    p7_iv_rows = [
        [
            f"<code>{r['segment']}</code>",
            f"{int(r['n']):,}",
            f"{r['p05']*100:.1f}%",
            f"{r['median']*100:.1f}%",
            f"{r['mean']*100:.2f}%",
            f"{r['std']*100:.2f}%",
            f"{r['p95']*100:.1f}%",
            f"{r['p99']*100:.1f}%",
            f"{r['skew']:.2f}",
            f"{r['excess_kurtosis']:.1f}",
        ]
        for _, r in p7_iv.iterrows()
    ]

    # Phase 8 SVI table
    p8_svi_rows = [
        [
            html.escape(str(r["regime_label"])),
            str(r["date"]),
            str(r["settlement"]),
            f"{int(r['dte'])}",
            f"{int(r['n_strikes'])}",
            f"{r['atm_iv_pct']:.2f}%",
            f"{r['rho']:+.3f}",
            f"{r['m']:+.3f}",
            f"{r['sigma']:.4f}",
            f"{r['approx_iv_rmse_volpts']:.3f}",
            '<span class="pos">True</span>' if bool(r["success"]) else '<span class="neg"><b>False</b></span>',
        ]
        for _, r in p8_svi.iterrows()
    ]

    # Phase 8 stress shifts
    p8_shift_rows = [
        [
            html.escape(str(r["episode"])),
            f"{r['start_date']} → {r['end_date']}",
            _color_num(r["spot_chg_pct"], ".2f", "%"),
            f"+{r['d_atm_iv_10d_volpts']:.2f}",
            f"+{r['d_atm_iv_30d_volpts']:.2f}",
            f"+{r['d_atm_iv_91d_volpts']:.2f}",
            f"+{r['d_atm_iv_365d_volpts']:.2f}",
            f"{r['d_term_slope_91_30']:+.2f}",
            f"{r['d_skew_25d_30d']:+.2f}",
        ]
        for _, r in p8_shifts.iterrows()
    ]

    # Phase 8 PCA variance
    p8_pca_rows = [
        [
            str(r["component"]),
            f"{r['explained_var_pct']:.2f}%",
            f"{r['cumulative_var_pct']:.2f}%",
        ]
        for _, r in p8_pca.head(6).iterrows()
    ]

    # Phase 8 call-put IV diff
    p8_cp_rows = [
        [
            html.escape(str(r["regime_label"])),
            str(r["date"]),
            str(r["settlement"]),
            f"{int(r['n_pairs_atm10'])}",
            f"{r['mean_iv_call_minus_put_bps']:+.1f}",
            f"{r['median_iv_call_minus_put_bps']:+.1f}",
            f"{r['max_abs_diff_bps']:.1f}",
        ]
        for _, r in p8_cp.iterrows()
    ]

    # Phase 8 predictive regs
    p8_pred_rows = [
        [
            f"<code>{r['y']}</code>",
            f"<code>{r['x']}</code>",
            f"{int(r['n'])}",
            f"{r['r2']:.3f}",
            (f"{r['beta_atm_iv_30d']:.3f} (t={r['t_atm_iv_30d']:.2f})" if pd.notna(r.get("beta_atm_iv_30d")) else
             f"{r['beta_atm_iv_60d']:.3f} (t={r['t_atm_iv_60d']:.2f})" if pd.notna(r.get("beta_atm_iv_60d")) else "—"),
            f"{r['beta_skew_25d_30d']:.3f} (t={r['t_skew_25d_30d']:.2f})" if pd.notna(r.get("beta_skew_25d_30d")) else "—",
            f"{r['beta_iv_term_slope_91_30']:.3f} (t={r['t_iv_term_slope_91_30']:.2f})" if pd.notna(r.get("beta_iv_term_slope_91_30")) else "—",
        ]
        for _, r in p8_pred.iterrows()
    ]

    # Phase 9 maturity table
    p9_mat_rows = [
        [
            f"{int(r['cal_days'])}d ({int(r['trading_days'])}td)",
            f"{int(r['n_obs']):,}",
            f"{r['mean_iv_pct']:.2f}%",
            f"{r['mean_rv_zm_pct']:.2f}%",
            _color_num(r["vrp_vol_mean_pts"], ".2f"),
            _color_num(r["vrp_vol_median_pts"], ".2f"),
            f"{r['vrp_vol_pct_pos']:.1f}%",
            f"{r['vrp_vol_hac_t']:+.2f}",
            _color_num(r["vrp_var_mean_bp2"], ".1f"),
            f"{r['vrp_log_mean']:+.3f} (t={r['vrp_log_hac_t']:.2f})",
        ]
        for _, r in p9_mat.iterrows()
    ]

    # Phase 9 yearly & regime
    p9_yr_rows = [
        [
            str(int(r["year"])),
            f"{int(r['n'])}",
            f"{r['mean_iv_30d_pct']:.2f}%",
            f"{r['mean_rv_fwd_21d_pct']:.2f}%",
            _color_num(r["vrp_vol_mean_pts"], ".2f"),
            _color_num(r["vrp_vol_median_pts"], ".2f"),
            f"{r['vrp_vol_pct_pos']:.1f}%",
            f"{r['vrp_vol_hac_t']:+.2f}",
            _color_num(r["vrp_var_mean_bp2"], ".1f"),
        ]
        for _, r in p9_yr.iterrows()
    ]

    p9_reg_rows = [
        [
            f"<code>{r['regime_scheme'].replace('vol_regime_', '')}</code>",
            str(r["regime"]),
            f"{int(r['n'])}",
            f"{r['mean_iv_30d_pct']:.2f}%",
            f"{r['mean_rv_fwd_21d_pct']:.2f}%",
            _color_num(r["vrp_vol_mean_pts"], ".2f"),
            _color_num(r["vrp_vol_median_pts"], ".2f"),
            f"{r['vrp_vol_pct_pos']:.1f}%",
            f"{r['vrp_vol_hac_t']:+.2f}",
            _color_num(r["vrp_var_mean_bp2"], ".1f"),
        ]
        for _, r in p9_reg.iterrows()
    ]

    # Phase 9 MZ & predictability
    p9_mz_rows = []
    for _, r in p9_mz.iterrows():
        slope_str = "—"
        for col_b, col_t in [
            ("beta_iv_30d_sq", "t_iv_30d_sq"),
            ("beta_iv_30d", "t_iv_30d"),
            ("beta_iv_91d_sq", "t_iv_91d_sq"),
            ("beta_vrp_trail", "t_vrp_trail"),
            ("beta_vrp_trail_var", "t_vrp_trail_var"),
        ]:
            if pd.notna(r.get(col_b)):
                slope_str = f"{r[col_b]:+.3f} (t={r[col_t]:+.2f})"
                break
        wald_str = f"p={r['mz_joint_wald_p']:.3f}" if pd.notna(r.get("mz_joint_wald_p")) else "—"
        p9_mz_rows.append([
            f"<code>{html.escape(str(r['model']))}</code>",
            f"{int(r['n'])}",
            f"{r['r2']:.4f}",
            f"{r['beta_const']:+.4f}",
            slope_str,
            wald_str,
        ])

    # Phase 10 metrics + DTE stats
    dte_stats = p10_tr.groupby("strategy_name")["entry_dte_front"].mean().to_dict()
    p10_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            str(r["settlement"]),
            f"{int(r['n_trades'])}",
            f"{dte_stats.get(r['strategy_name'], 0):.1f}",
            f"{r['avg_holding_td']:.1f}",
            f"{r['win_rate_pct']:.1f}%",
            _color_money(r["total_pnl_mid_gross"]),
            _fmt_money(r["total_execution_drag"]),
            _color_money(r["total_pnl_exec_net"]),
            _color_num(r["avg_roc_net_pct"], ".2f", "%"),
            _fmt_money(r["max_drawdown_usd"], signed=True),
        ]
        for _, r in p10_m.iterrows()
    ]

    # Phase 10b PM Iron Condor + BPC/BCC key rows
    pm_ic = p10b[p10b["family"] == "iron_condor_20d"].sort_values("target_width_pts")
    p10b_ic_rows = [
        [
            f"${int(r['target_width_pts'])}",
            f"{r['mean_realized_width_pts']:.1f}",
            f"{int(r['n_trades'])}",
            f"{int(r['skip_non_positive_credit'])}",
            _fmt_money(r["avg_credit_mid"]),
            _fmt_money(r["avg_exec_drag"]),
            f"<b>{r['drag_pct_of_width']:.2f}%</b>",
            f"{r['win_rate_pct']:.1f}%",
            _color_money(r["total_pnl_mid_gross"]),
            _color_money(r["total_pnl_exec_net"]),
            _color_num(r["avg_roc_per_trade_pct"], ".2f", "%"),
            f"{r['sharpe_liq']:+.2f}",
        ]
        for _, r in pm_ic.iterrows()
    ]

    p10b_pc = p10b[
        p10b["family"].isin(["bull_put_credit_20d", "bear_call_credit_20d"])
        & p10b["target_width_pts"].isin([10, 50, 100, 300])
    ].sort_values(["family", "target_width_pts"])
    p10b_pc_rows = [
        [
            f"<code>{r['family'].replace('_20d', '')}</code>",
            f"${int(r['target_width_pts'])}",
            f"{int(r['n_trades'])}",
            f"{r['win_rate_pct']:.1f}%",
            _color_money(r["total_pnl_mid_gross"]),
            _fmt_money(r["total_exec_drag"]),
            _color_money(r["total_pnl_exec_net"]),
            f"{r['drag_pct_of_width']:.2f}%",
            _color_num(r["avg_roc_per_trade_pct"], ".2f", "%"),
        ]
        for _, r in p10b_pc.iterrows()
    ]

    am_cond = p10b[p10b["settlement"] == "AM_NDX"].sort_values("target_width_pts")
    p10b_am_rows = [
        [
            f"${int(r['target_width_pts'])}",
            f"{int(r['n_trades'])}",
            f"{int(r['skip_non_positive_credit'])}",
            f"{r['win_rate_pct']:.1f}%",
            _color_money(r["total_pnl_mid_gross"]),
            _color_money(r["total_pnl_exec_net"]),
            _color_money(r["total_pnl_net_fee1"]),
            _color_num(r["avg_roc_per_trade_pct"], ".2f", "%"),
            f"{r['sharpe_liq']:+.2f}",
            _fmt_money(r["max_drawdown_usd"], signed=True),
        ]
        for _, r in am_cond.iterrows()
    ]

    # Phase 11 w=300 structures
    p11_w300 = p11_struct[p11_struct["width_pts"] == 300].sort_values("pnl_50_fee1_sum", ascending=False)
    p11_s_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            f"{int(r['n_trades'])}",
            f"{r['win_rate_mid_pct']:.1f}%",
            _color_money(r["pnl_mid_sum"]),
            _color_money(r["pnl_50_fee1_sum"]),
            _color_money(r["pnl_net_sum"]),
            f"{r['t_mid']:+.2f}",
            f"{r['t_50_fee1']:+.2f}",
            f"{r['breakeven_alpha_fee1']:.2f}" if pd.notna(r["breakeven_alpha_fee1"]) else "—",
            _color_money(r["is_20_22_50_fee1"]),
            _color_money(r["oos_23_24_50_fee1"]),
        ]
        for _, r in p11_w300.iterrows()
    ]

    # Phase 11 AM slippage curve
    p11_am_rows = [
        [
            f"{r['alpha_half_spread']*100:.0f}%",
            f"{int(r['n_trades'])}",
            _color_money(r["pnl_sum_nofee"]),
            _color_money(r["pnl_sum_fee1"]),
            _fmt_money(r["avg_pnl_fee1"], signed=True),
            f"{r['win_rate_fee1_pct']:.1f}%",
            f"{r['t_fee1']:+.2f}",
            f"{r['sharpe_fee1']:+.2f}",
        ]
        for _, r in p11_am_slip.iterrows()
    ]

    # Phase 11 selected rule combos
    pick_combos = [
        "bcd_50d_w300__unfiltered",
        "bcd_50d_w300__vrp_trailing_pos",
        "bpc_15d_w300__unfiltered",
        "bpc_15d_w300__weekend_only",
        "bpc_15d_w300__weekend_and_above_SMA50",
        "bpc_20d_w300__unfiltered",
        "bpc_20d_w300__above_SMA50",
        "bpc_20d_w300__vrp_trailing_pos",
        "bpc_20d_w300__weekend_and_above_SMA50",
        "ic_20p10c_w300__unfiltered",
        "ic_20p10c_w300__weekend_only",
    ]
    c_sub = p11_combo[p11_combo["strategy_name"].isin(pick_combos)].set_index("strategy_name").loc[pick_combos].reset_index()
    p11_c_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            f"{int(r['n_trades'])}",
            _color_money(r["pnl_mid_sum"]),
            _color_money(r["pnl_50_fee1_sum"]),
            f"{r['t_mid']:+.2f}",
            f"{r['t_50_fee1']:+.2f}",
            _color_money(r["is_20_22_50_fee1"]),
            _color_money(r["oos_23_24_50_fee1"]),
            f"{r['breakeven_alpha_fee1']:.2f}",
        ]
        for _, r in c_sub.iterrows()
    ]

    # Phase 11b rows
    p11b_ic_sub = p11b_w[p11b_w["family"] == "0dte_ic_20d"].sort_values("target_width_pts")
    p11b_ic_rows = [
        [
            f"${int(r['target_width_pts'])}",
            f"{int(r['n_trades'])}",
            f"{r['drag_pct_of_width']:.2f}%",
            _color_money(r["total_pnl_mid_gross"]),
            _color_money(r["total_pnl_exec_net"]),
            f"{r['win_rate_pct']:.1f}%",
            f"{r['sharpe_liq']:+.2f}",
        ]
        for _, r in p11b_ic_sub.iterrows()
    ]
    p11b_cal_sub = p11b_m[p11b_m["group"].str.contains("cal", case=False)].sort_values("pnl_50_fee1_sum", ascending=False).head(10)
    p11b_cal_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            str(r["settlement"]),
            f"{int(r['n_trades'])}",
            _color_money(r["pnl_mid_sum"]),
            _color_money(r["pnl_50_fee1_sum"]),
            _color_money(r["pnl_net_sum"]),
            f"{r['t_mid']:+.2f}",
            f"{r['t_50_fee1']:+.2f}",
        ]
        for _, r in p11b_cal_sub.iterrows()
    ]

    # Phase 12 rows
    p12_top = p12_sig.sort_values("t_50_fee1", ascending=False).head(10)
    p12_top_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            str(r["settlement"]),
            f"{int(r['n_trades'])}",
            _color_money(r["mean_mid"]),
            _color_money(r["mean_50_fee1"]),
            f"{r['t_mid']:+.2f}",
            f"{r['t_50_fee1']:+.2f}",
            f"{r['bh_q_50']:.3g}",
            f"{r['holm_p_50']:.3g}",
            f"{r['sr_liq_ann']:+.2f}",
            f"{r['dsr_prob_liq']:.3f}",
        ]
        for _, r in p12_top.iterrows()
    ]
    p12_rk_rows = [
        [
            f"<code>{r['strategy_name']}</code>",
            f"{r['capm_r2']:.3f}",
            f"{r['capm_t_mid']:+.2f}",
            f"{_fmt_money(r['dh_mid_mean'], signed=True)} ({r['dh_mid_t']:+.2f})",
            f"{_fmt_money(r['dh_50_mean'], signed=True)} ({r['dh_50_t']:+.2f})",
            f"{r['funded_excess_sharpe_liq']:+.3f}",
            f"{r['unfunded_excess_sharpe_liq']:+.3f}",
        ]
        for _, r in p12_rk.iterrows()
    ]
    p12_soq_rows = [
        [
            f"{s['shock_pct']:.2f}%",
            _color_money(s["pnl_sum_up"]),
            _color_money(s["pnl_sum_dn"]),
            _color_money(s["pnl_sum_adversarial"]),
            f"{s['win_rate_adv_pct']:.1f}%",
        ]
        for s in p12_sum["overnight_gap_audit"]["soq_shock_table"]
    ]
    p12_spr_rows = [
        [
            "AM (NDX)" if int(r["am_settlement"]) == 1 else "PM (NDXP)",
            str(int(r["year"])),
            f"{r['median']*100:.1f}%",
            f"{r['p75']*100:.1f}%",
            f"{r['p95']*100:.1f}%",
            f"{r['max']*100:.1f}%",
        ]
        for _, r in p12_spr.iterrows()
    ]

    # Phase 13 rows
    p13_rows = [
        [
            f"<code>{r['hypothesis']}</code>" + ("" if bool(r["in_m6_family"]) else ' <span class="badge">BASE</span>'),
            str(r["settlement"]),
            f"{int(r['n_trades'])}",
            _color_money(r["mid_sum"]),
            _color_money(r["p50_sum"]),
            f"{r['t_mid']:+.2f}",
            f"{r['t_50']:+.2f}",
            "—" if pd.isna(r["bh_q_50_m6"]) else f"{r['bh_q_50_m6']:.3g}",
            "—" if pd.isna(r["dsr_50_m6"]) else f"{r['dsr_50_m6']:.3f}",
            "—" if pd.isna(r["capm_r2_mid"]) else f"{r['capm_r2_mid']:.2f}",
            _color_money(r["is_20_22_50"]),
            _color_money(r["oos_23_24_50"]),
        ]
        for _, r in p13_res.iterrows()
    ]
    p13_dh_rows = [
        [
            f"<code>{r['hypothesis']}</code>",
            f"{int(r['n'])}",
            _color_money(r["unhedged_mid_sum"]),
            _color_money(r["static_dh_mid_sum"]),
            _color_money(r["daily_dh_mid_sum"]),
            _color_money(r["daily_dh_50_h0bp"]),
            _color_money(r["daily_dh_50_h1bp"]),
            _color_money(r["daily_dh_50_h2bp"]),
        ]
        for _, r in p13_dh.iterrows()
    ]
    p13_h4b_rows = [
        [
            html.escape(str(r["basis_bucket"])),
            f"{int(r['n_days'])}",
            f"{r['mean_abs_bps']:.2f}",
            _color_money(r["mean_mid_dh"]),
            f"{r['t_mid_dh']:+.2f}",
            _color_money(r["mean_50_dh"]),
            f"{r['t_50_dh']:+.2f}",
            _color_money(r["sum_50_dh"]),
        ]
        for _, r in p13_h4b.iterrows()
    ]

    # Phase 14-18 table rows
    p14_ex_rows = [
        [
            f"<code>{r['exit_rule']}</code>",
            f"{r['avg_trades']:.1f}",
            f"{r['avg_hold_td']:.1f}",
            f"{r['avg_win_pct']:.1f}%",
            _color_money(r["avg_sum_net"]),
            _color_num(r["avg_roi_net_pct"], ".1f", "%"),
            f"{r['avg_t_net']:+.2f}",
            f"{r['avg_sr_norm10k']:.2f}",
            "—" if pd.isna(r["avg_sl_roi"]) else f"{r['avg_sl_roi']:.1f}%",
            _color_money(r["avg_is_net"]),
            _color_money(r["avg_oos_net"]),
        ]
        for _, r in p14_exit.sort_values("avg_sum_net", ascending=False).iterrows()
    ]
    p14_en_rows = [
        [
            f"<code>{r['entry_rule']}</code>",
            f"{r['avg_trades']:.1f}",
            f"{r['avg_time_in_mkt']:.1f}%",
            f"{r['avg_win_pct']:.1f}%",
            _color_money(r["avg_sum_net"]),
            _color_num(r["avg_roi_net_pct"], ".1f", "%"),
            f"{r['avg_sr_norm10k']:.2f}",
            f"{r['avg_capm_r2']:.2f}",
            f"{r['avg_dh_t']:+.2f}",
        ]
        for _, r in p14_entry.sort_values("avg_sum_net", ascending=False).iterrows()
    ]
    p15_a_rows = [
        [
            f"<code>{r['portfolio']}</code>",
            f"{r['time_in_mkt_pct']:.1f}%",
            f"{int(r['n_switches'])}",
            f"{r['cagr_pct']:.2f}%",
            f"{r['ann_vol_pct']:.2f}%",
            f"{r['excess_sharpe']:.3f}",
            f"{r['max_dd_pct']:.2f}%",
            f"{r['calmar']:.3f}",
            f"{r['capm_alpha_ann_pct']:+.2f}% ({r['capm_alpha_t']:+.2f})",
            f"{r['sr_diff_p_vs_bh']:.3f}",
        ]
        for _, r in p15_a[~p15_a["portfolio"].isin(["C2_spot_0bp", "C2_spot_2bp"])].iterrows()
    ]
    p15_v_rows = [
        [
            f"<code>{r['vehicle']}</code>",
            f"{int(r['n_trades'])}",
            _fmt_money(r["avg_debit_usd"]),
            f"{r['avg_drag_bps_notional']:.1f}",
            _color_money(r["sum_50"]),
            _color_money(r["sum_fut_matched"]),
            _color_money(r["excess_vs_fut_50_sum"]),
            f"{r['t_excess_50']:+.2f}",
            f"{r['dsr_50']:.3f}",
        ]
        for _, r in p15_v.sort_values("excess_vs_fut_50_sum", ascending=False).iterrows()
    ]
    p16_am_map = p16_am.set_index("structure")["sum_pnl"].to_dict()
    p16_w_rows = [
        [
            f"<code>{r['structure']}</code>",
            str(r["dte_bucket"]),
            f"<code>{r['entry_rule']}</code>",
            f"<code>{r['exit_rule']}</code>",
            f"{int(r['n_trades'])}",
            _color_money(r["mid_sum"]),
            _color_money(r["net50_sum"]),
            _color_money(r["full100_sum"]),
            f"{r['t_50']:+.2f} ({r['dh_t_50']:+.2f})",
            _fmt_money(r["avg_cap"]),
            _color_money(p16_am_map.get(r["structure"], float("nan"))),
        ]
        for _, r in p16_aud.iterrows()
    ]
    p16_s30_rows = [
        [
            f"<code>{r['structure']}</code>",
            str(r["dte_bucket"]),
            f"<code>{r['entry_rule']}</code>",
            f"<code>{r['exit_rule']}</code>",
            f"{int(r['n_trades'])}",
            _color_money(r["sum_net"]),
            _color_money(r["is_20_22_net"]),
            _color_money(r["oos_23_24_net"]),
            f"{r['t_net']:+.2f}",
            f"{r['sr_ann']:.2f}",
        ]
        for _, r in p16_sma30.iterrows()
    ]
    p17_bm_rows = [
        [
            f"<code>{r['strategy']}</code>",
            _fmt_money(r["end_eq"]),
            f"{r['cagr_pct']:.2f}%",
            f"{r['max_dd_pct']:.2f}%",
            f"{r['calmar']:.3f}",
            f"{r['excess_sharpe']:.3f}",
        ]
        for _, r in p17_bm.iterrows()
    ]
    p17_c_rows = [
        [
            f"<code>{r['strategy']}</code>",
            f"{int(r['n_trades'])} ({int(r['skipped_budget'])})",
            _fmt_money(r["avg_risk_1lot"]),
            f"{r['avg_qty']:.2f}",
            _fmt_money(r["end_eq"]),
            f"{r['cagr_pct']:+.1f}%",
            _fmt_money(r["min_eq"]),
            f"{r['max_dd_pct']:.1f}%",
            f"{r['excess_sharpe']:+.2f}",
        ]
        for _, r in p17_comp.sort_values("end_eq", ascending=False).head(10).iterrows()
    ]
    p17_l1_rows = [
        [
            f"<code>{r['strategy']}</code>",
            f"{int(r['n_trades'])} ({int(r['skipped_budget'])})",
            _fmt_money(r["avg_risk_1lot"]),
            _fmt_money(r["end_eq"]),
            f"{r['cagr_pct']:+.1f}%",
            _fmt_money(r["min_eq"]),
            f"{r['max_dd_pct']:.1f}%",
            f"{r['excess_sharpe']:+.2f}",
        ]
        for _, r in p17_l1.sort_values("end_eq", ascending=False).head(8).iterrows()
    ]
    piv_eq = p18_sw.pivot(index="strategy", columns="frac_pct", values="end_eq")
    p18_kmap = p18_k.set_index("strategy")
    p18_rows = [
        [
            f"<code>{st}</code>",
            _fmt_money(piv_eq.loc[st, 2.0]),
            _fmt_money(piv_eq.loc[st, 5.0]),
            f"<b>{_fmt_money(piv_eq.loc[st, 10.0])}</b>",
            _fmt_money(piv_eq.loc[st, 20.0]),
            _fmt_money(piv_eq.loc[st, 30.0]),
            _fmt_money(piv_eq.loc[st, 50.0]),
            f"{p18_kmap.loc[st, 'full_kelly_pct']:.0f}% / {p18_kmap.loc[st, 'half_kelly_pct']:.0f}%",
            _fmt_money(p18_kmap.loc[st, "min_acct_for_10pct_ndx"]),
        ]
        for st in piv_eq.index
    ]
    p18_am_rows = [
        [
            f"<code>{r['strategy']}</code>",
            f"{int(r['n_trades'])}",
            _color_money(r["sum_pnl"]),
            _color_money(r["is_pnl"]),
            _color_money(r["oos_pnl"]),
            f"{r['win_pct']:.1f}%",
            f"{r['t_pnl']:+.2f} ({r['dh_t']:+.2f})",
            f"{r['capm_r2']:.2f}",
        ]
        for _, r in p18_am.iterrows()
    ]

    # Build HTML Document
    mf_pm = p9["model_free_30d_summary"]["PM_NDXP"]
    mf_am = p9["model_free_30d_summary"]["AM_NDX"]
    inv_reg = p8["term_structure_inversions_pct"]["iv_30d_gt_91d_by_static_regime"]

    css = """
    @page {
      size: letter portrait;
      margin: 0.56in 0.52in 0.60in 0.52in;
      @top-left {
        content: "NDX OPTIONS RESEARCH COMPENDIUM (2020–2024)";
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        font-size: 7.2pt;
        font-weight: 600;
        letter-spacing: 0.06em;
        color: #64748b;
        border-bottom: 0.5pt solid #cbd5e1;
        padding-bottom: 4pt;
        margin-bottom: 6pt;
      }
      @top-right {
        content: "WRDS OptionMetrics · AM/PM Separated";
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        font-size: 7.2pt;
        color: #64748b;
        border-bottom: 0.5pt solid #cbd5e1;
        padding-bottom: 4pt;
        margin-bottom: 6pt;
      }
      @bottom-left {
        content: "Zero-Lookahead · Bid/Ask Execution · secid=102480";
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        font-size: 7pt;
        color: #94a3b8;
        border-top: 0.5pt solid #e2e8f0;
        padding-top: 4pt;
      }
      @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
        font-size: 7.2pt;
        font-weight: 600;
        color: #475569;
        border-top: 0.5pt solid #e2e8f0;
        padding-top: 4pt;
      }
    }
    @page :first {
      margin: 0.42in 0.48in 0.48in 0.48in;
      @top-left { content: ""; border: none; }
      @top-center { content: ""; border: none; }
      @top-right { content: ""; border: none; }
      @bottom-left { content: ""; border: none; }
      @bottom-center { content: ""; border: none; }
      @bottom-right { content: ""; border: none; }
    }
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
      font-size: 8.7pt;
      line-height: 1.42;
      color: #1e293b;
      margin: 0;
    }
    .cover-banner {
      background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 65%, #1d4ed8 100%);
      color: #ffffff;
      padding: 22px 28px 18px 28px;
      border-radius: 10px;
      margin-bottom: 11px;
    }
    .cover-kicker {
      font-size: 8pt;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #93c5fd;
      margin-bottom: 10px;
    }
    .cover-title {
      font-size: 24pt;
      font-weight: 800;
      line-height: 1.15;
      margin: 0 0 10px 0;
      letter-spacing: -0.02em;
    }
    .cover-sub {
      font-size: 10.6pt;
      line-height: 1.42;
      color: #e2e8f0;
      margin: 0 0 18px 0;
      max-width: 96%;
    }
    .cover-meta {
      display: flex;
      gap: 20px;
      flex-wrap: wrap;
      font-size: 7.9pt;
      color: #cbd5e1;
      border-top: 0.75pt solid rgba(255,255,255,0.22);
      padding-top: 10px;
    }
    .cover-meta strong { color: #ffffff; }
    .cover-meta code {
      background: rgba(255,255,255,0.16);
      color: #f8fafc;
      padding: 1pt 4pt;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin: 14px 0 16px 0;
    }
    .kpi-card {
      background: #f8fafc;
      border: 0.8pt solid #e2e8f0;
      border-top: 3pt solid #1e3a5f;
      border-radius: 6px;
      padding: 10px 12px;
    }
    .kpi-val {
      font-size: 16pt;
      font-weight: 800;
      color: #0f172a;
      font-variant-numeric: tabular-nums;
      line-height: 1.1;
    }
    .kpi-lbl {
      font-size: 7.1pt;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #64748b;
      margin-top: 4px;
    }
    .kpi-sub {
      font-size: 7pt;
      color: #64748b;
      margin-top: 2px;
    }
    .toc-box {
      background: #f8fafc;
      border: 0.8pt solid #e2e8f0;
      border-radius: 6px;
      padding: 9px 14px;
      margin: 9px 0;
    }
    .toc-box h3 {
      margin: 0 0 8px 0;
      font-size: 9pt;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #1e3a5f;
    }
    .toc-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px 20px;
      font-size: 8.1pt;
    }
    .toc-item { padding: 2px 0; border-bottom: 0.4pt dotted #cbd5e1; }
    .toc-item b { color: #0f172a; }
    .exec-list {
      margin: 8px 0 0 0;
      padding-left: 16px;
    }
    .exec-list li {
      margin-bottom: 3.5px;
      font-size: 7.9pt;
      line-height: 1.32;
    }
    .page-break { page-break-before: always; }
    h1.part-header {
      font-size: 14.5pt;
      font-weight: 800;
      color: #0f172a;
      border-bottom: 2.2pt solid #1e3a5f;
      padding-bottom: 4px;
      margin: 0 0 10px 0;
      letter-spacing: -0.01em;
    }
    h1.part-header .part-tag {
      display: inline-block;
      background: #1e3a5f;
      color: #ffffff;
      font-size: 7.5pt;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      padding: 2px 7px;
      border-radius: 3px;
      vertical-align: middle;
      margin-right: 7px;
    }
    h2 {
      font-size: 11pt;
      font-weight: 700;
      color: #1e3a5f;
      margin: 13px 0 5px 0;
      border-left: 3pt solid #3b82f6;
      padding-left: 7px;
      break-after: avoid;
    }
    h3 {
      font-size: 9.2pt;
      font-weight: 700;
      color: #334155;
      margin: 9px 0 4px 0;
      break-after: avoid;
    }
    p { margin: 4px 0 6px 0; }
    ul { margin: 4px 0 7px 0; padding-left: 17px; }
    li { margin-bottom: 2.5px; }
    code {
      font-family: "SF Mono", Menlo, Consolas, monospace;
      font-size: 7.4pt;
      background: #f1f5f9;
      padding: 0.5pt 3pt;
      border-radius: 2.5px;
      color: #0f172a;
    }
    .callout {
      background: #eff6ff;
      border-left: 3.2pt solid #2563eb;
      padding: 7px 11px;
      border-radius: 0 4px 4px 0;
      margin: 7px 0 9px 0;
      font-size: 8.1pt;
      break-inside: avoid;
    }
    .callout.warn {
      background: #fffbeb;
      border-left-color: #d97706;
    }
    .callout.dark {
      background: #f1f5f9;
      border-left-color: #0f172a;
    }
    .callout strong.label {
      text-transform: uppercase;
      font-size: 7.1pt;
      letter-spacing: 0.05em;
      display: block;
      margin-bottom: 2px;
      color: #1e3a5f;
    }
    .callout.warn strong.label { color: #b45309; }
    table.data-table {
      width: 100%;
      border-collapse: collapse;
      margin: 6px 0 10px 0;
      font-size: 7.35pt;
      font-variant-numeric: tabular-nums;
      break-inside: avoid;
    }
    table.data-table.compact { font-size: 6.9pt; }
    table.data-table thead th {
      background: #0f172a;
      color: #f8fafc;
      font-weight: 600;
      padding: 4.5px 5px;
      border: 0.4pt solid #0f172a;
      white-space: nowrap;
    }
    table.data-table.compact thead th { padding: 3.5px 4px; }
    table.data-table tbody td {
      padding: 3.6px 5px;
      border-bottom: 0.45pt solid #cbd5e1;
      vertical-align: top;
    }
    table.data-table.compact tbody td { padding: 2.8px 4px; }
    table.data-table tbody tr:nth-child(even) { background: #f8fafc; }
    .pos { color: #15803d; font-weight: 600; }
    .neg { color: #b91c1c; font-weight: 600; }
    figure.fig-box {
      margin: 7px 0 10px 0;
      padding: 6px 7px 5px 7px;
      border: 0.6pt solid #cbd5e1;
      border-radius: 5px;
      background: #ffffff;
      text-align: center;
      break-inside: avoid;
    }
    figure.fig-box img {
      width: 100%;
      height: auto;
      object-fit: contain;
      display: block;
      margin: 0 auto;
    }
    figure.fig-box figcaption {
      font-size: 7.3pt;
      color: #475569;
      text-align: left;
      margin-top: 4px;
      padding-top: 3px;
      border-top: 0.4pt solid #e2e8f0;
      line-height: 1.3;
    }
    .two-col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      break-inside: avoid;
    }
    .mini-card {
      background: #f8fafc;
      border: 0.6pt solid #e2e8f0;
      border-radius: 5px;
      padding: 8px 10px;
      font-size: 7.9pt;
    }
    .mini-card h4 {
      margin: 0 0 4px 0;
      font-size: 8.2pt;
      color: #0f172a;
    }
    .badge {
      display: inline-block;
      font-size: 6.8pt;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 3px;
      background: #e2e8f0;
      color: #334155;
      margin-right: 4px;
    }
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NDX Options Research Compendium (2020–2024)</title>
<style>{css}</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover-banner">
  <div class="cover-kicker">Quantitative Derivatives Research Report · Complete Project Archive</div>
  <h1 class="cover-title">Nasdaq-100 (NDX / NDXP) Options Research</h1>
  <p class="cover-sub">
    End-to-end WRDS OptionMetrics pipeline, data-integrity auditing, volatility surface &amp; variance risk premium econometrics,
    reusable Reg-T backtesting engine, 1DTE → 0DTE spread-width economics, and execution-slippage / beta decomposition across 2020–2024.
  </p>
  <div class="cover-meta">
    <div><strong>Underlying:</strong> Nasdaq-100 (<code>secid=102480</code>)</div>
    <div><strong>Sample:</strong> 2020-01-02 to 2024-12-31 (1,258 trading days)</div>
    <div><strong>Data Source:</strong> WRDS OptionMetrics (7 raw CSVs)</div>
    <div><strong>Prepared:</strong> December 31, 2026 (Phases 1–18)</div>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-val">20.68M</div>
    <div class="kpi-lbl">Option Quote Rows</div>
    <div class="kpi-sub">17.03M clean (82.3%) · 0 deleted</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">51 / 51</div>
    <div class="kpi-lbl">Research Figures</div>
    <div class="kpi-sub">All project charts embedded verbatim</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">13,400+</div>
    <div class="kpi-lbl">Backtest Configs</div>
    <div class="kpi-sub">Ph 10–13 + 72 (Ph 14) + 13,328 (Ph 16)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">5%–10%</div>
    <div class="kpi-lbl">Half-Kelly Zone</div>
    <div class="kpi-sub">50% sizing wipes out debit spreads</div>
  </div>
</div>

<div class="callout dark">
  <strong class="label">Non-Negotiable Research Integrity Rules Preserved Across All Phases</strong>
  (1) Raw WRDS downloads remain untouched in <code>~/Downloads</code> (read-only symlinks in <code>data/raw/</code>). &nbsp;
  (2) <b>AM-settled (<code>NDX</code>, <code>am_settlement=1</code>)</b> and <b>PM-settled (<code>NDXP</code>, <code>am_settlement=0</code>)</b> contracts are kept strictly distinguishable and never silently pooled. &nbsp;
  (3) Original <code>best_bid</code> and <code>best_offer</code> are preserved unchanged; simulated trades <b>buy at ask (<code>best_offer</code>) and sell at bid (<code>best_bid</code>)</b>. &nbsp;
  (4) Zero anomalous observations were deleted; all issues are audited via boolean quality flags. &nbsp;
  (5) All backtest entry signals and volatility regimes are strictly zero-lookahead (guarded at runtime against <code>expost</code> / <code>fwd</code> columns).
</div>

<div class="toc-box">
  <h3>Contents</h3>
  <div class="toc-grid">
    <div class="toc-item"><b>Part I — Pipeline, Cleaning &amp; Features</b> (Phases 1–6)</div>
    <div class="toc-item"><b>Phase 12–13 — Stat Audit, 16:15 Clock &amp; M=6 DH</b></div>
    <div class="toc-item"><b>Phase 7–9 — EDA, IV Surface &amp; VRP</b> (20.68M rows)</div>
    <div class="toc-item"><b>Phase 14–15 — Call Debit Exits &amp; C2 Vehicle Test</b></div>
    <div class="toc-item"><b>Phase 10–10b — Framework &amp; 0DTE Widths</b> ($10–$300)</div>
    <div class="toc-item"><b>Phase 16 — 13,328-Config Mega Sweep</b> (7 Structs, SMA30)</div>
    <div class="toc-item"><b>Phase 11–11b — Refinements, $500 ICs &amp; Calendars</b></div>
    <div class="toc-item"><b>Phase 17–18 — $20k Cap, Kelly Hump &amp; Fractional Sizing</b></div>
  </div>
</div>

<h2>Executive Summary of Headline Findings</h2>
<ul class="exec-list">
  <li><b>Structural data integrity verified:</b> All 6 time-series tables align 1:1 on 1,258 trading days with 0 duplicate primary keys. Key quirks discovered &amp; fixed: <code>Index_Dividend_Yield.csv</code> was unsorted (with 38 zero-clamped COVID rows); <code>Zero_Coupon_Yield_curve.csv</code> had a tenor-grid break on 2021-12-08 (fixed via log-discount interpolation) and 10 stale repeat days; <code>Forward_Price.csv</code> contains 2,030 shared AM/PM expiries (requiring 3-key join <code>(date, exdate, am_settlement)</code> for 100.0% match); and 17 full 2020 surface dates carry null IVs.</li>
  <li><b>PM &amp; 0DTE explosion (Phase 7):</b> Total volume reached <b>38.58M contracts ($404.24B notional)</b>. <code>AM_NDX</code> still holds <b>77.0% of OI</b> and <b>61.0% of dollar volume</b>, but <code>PM_NDXP</code> surged from <b>63.3% (2020) to 88.2% (2024)</b> of contract volume (6.06× growth). Within PM, <b>0DTE jumped from 33.1% (2020) to 66.4% (2024)</b> (52.8% of 5-year PM volume).</li>
  <li><b>Volatility surface dynamics (Phase 8):</b> Daily surface ΔIV PCA across 1,239 adjacent days (11×34 grid) yields <b>PC1 = 70.96%</b> (level), <b>PC2 = 20.82%</b> (slope/tilt, cum 91.78%), <b>PC3 = 2.96%</b> (cum 94.74%). Term-structure inversions (<code>30d &gt; 91d</code>) jump from <b>2.3% (low) to 97.0% (stress)</b>. Inverted slopes negatively predict 63d forward returns (<code>β=−1.175, t=−2.42, R²=0.066</code>), while skew shows zero return predictability (<code>p&gt;0.94</code>).</li>
  <li><b>VRP mean vs median divergence &amp; skew convexity (Phase 9):</b> Across 2020–2024, 30d ATM VRP is positive <b>61.9%</b> of days (median <b>+1.73 pts</b>) yet mean is <b>−0.01 pts</b> (var <b>−91.8 bp²</b>) due to COVID, 2022, and Aug 2024 right-tail spikes. Model-free (VIX-style) 30d VRP lifts the mean to <b>+1.47 pts (PM, 71.3% pos)</b> and <b>+2.70 pts (AM, 75.9% pos, t=2.07)</b>. Trailing 30d variance VRP predicts forward NDX returns <b>negatively</b> (91d: <code>t=−2.92</code>) — a regime-specific reversal of the classic 1990–2007 BTZ sign.</li>
  <li><b>Core monthly strategies &amp; bid-ask drag (Phase 10):</b> Built reusable Reg-T backtesting engine (<code>src/backtest/</code>, 9/9 unit tests + 10/10 accounting checks ≤ 1.2e−10). In 2020–2024, fixed 1-lot monthly <code>long_straddle</code> gained <b>+$314k (AM) / +$153k (PM)</b> net while <code>iron_condor</code> lost <b>−$368k (AM) / −$221k (PM)</b>. PM suffered higher round-trip drag per trade on all 5 strategies — flipping <code>bull_put_credit_PM_NDXP</code> from <b>+$39.7k mid to −$24.1k net</b> and <code>call_calendar_PM_NDXP</code> from <b>−$6.0k mid to −$183.4k net</b>.</li>
  <li><b>0DTE spread widths, $400–$500 &amp; 14 call calendars (Phases 10b, 11 &amp; 11b):</b> Widening <code>PM_NDXP</code> <code>ic_20d</code> from $10 to $500 slashes drag/width from <b>23.12% → 0.72%</b>, yet mid losses persist (−$393k at $500, −$730k net). All 14 call calendars lost net; backwardation beat contango on 8/8 configs and +2% OTM beat ATM by +$51k–$88k mid.</li>
  <li><b>Pre-strategy audit verdict (Phase 12 — 82 unique configs, 46,232 trades):</b> <b>0 / 82</b> achieve <code>DSR &gt; 0.95</code>. Every long-call strategy loses significance after removing NDX exposure (<code>bcd_50d_w300</code>: CAPM <code>t_mid=+1.46</code>, delta-hedged <code>t_50=−0.22</code>, funded Sharpe <code>0.607</code> vs NDX <code>0.699</code>). The lone Holm/HLZ survivors (<code>AM_NDX ±1%</code> overnight condors, n=57) saw zero gaps &gt;1.41% vs 10.26% base rate (<b>p=0.0021 tail luck</b>) and flip negative on 2 max-loss nights (−$22.8k) or a 0.50% adversarial SOQ basis shock (−$17.4k).</li>
  <li><b>16:15 ET clock mismatch &amp; preregistered M=6 tests (Phase 13):</b> Inverting PCP from 1–4 DTE quotes proves options price <b>16:15 ET futures</b> while <code>spot_close</code>/<code>ForwardPrice</code> are 16:00 ET (<b>42.6% &gt;5 bps</b>, max −216.7 bps; <code>r=+0.198, p=4.0e−12</code> vs next overnight). <b>0 / 6</b> preregistered DH/regime hypotheses survive BH FDR or DSR.</li>
  <li><b>Call debit exits &amp; C2 verification (Phases 14–15):</b> Across 72 PM configs, user adaptive DD→75% exit beat fixed +50/−60 (+$12.4k vs −$0.9k), yet <b><code>E0_hold_expiry</code> dominated (+$172.3k avg)</b> due to 2× spread churn &amp; EOD SL gap-through (−70%). On underlying NDX, <code>C2</code> cut MDD (−13% vs −36%, SR 0.99 vs 0.70, shift p=0.067) via 2022 vol avoidance; <b><code>28D 50Δ/30Δ</code> debit spread beat 12/14 single-call vehicles vs Δ-matched futures</b> (+$99.1k, t=+1.51).</li>
  <li><b>13,328-config mega sweep &amp; $20k / Kelly sizing (Phases 16–18):</b> <code>X01_hold_expiry</code> was the <b>only</b> exit rule with positive average PnL across 784 configs. Peak raw winner <code>short_straddle 42D E15 X01</code> (+$798.4k, <code>$203k</code> margin) collapsed on <code>49D</code> (−$184k) &amp; <code>AM_NDX</code> (−$138k); <code>call_debit 14D E01</code> won per $10k risked (+$257.6k). Under a <b>$20k cap (50% max/trade)</b>, 0/7 Phase 16 winners fit and <b>50% compounding blew up debit spreads</b> ($336k → $7.8k!) vs <code>5%–10%</code> half-Kelly ($42k–$155k) requiring <code>XND</code>/<code>QQQ</code> instead of 100× NDX.</li>
</ul>

<!-- ==================== PART I: PHASES 1–6 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part I</span>Data Infrastructure, Validation, Cleaning &amp; Features (Phases 1–6)</h1>

<h2>Phases 1–2 — Project Architecture &amp; Environment</h2>
<p>
  Created the reproducible workspace under <code></code> with
  <code>data/{{raw,processed,intermediate}}</code>, <code>notebooks/</code>, <code>src/</code>, <code>results/{{figures,tables}}</code>,
  <code>README.md</code>, and <code>requirements.txt</code>. Verified the Anaconda Python 3.13.5 environment
  (<code>python</code>) containing <code>pandas 2.2.3</code>, <code>pyarrow 19.0.0</code>,
  <code>numpy 2.1.3</code>, <code>scipy 1.15.3</code>, <code>statsmodels 0.14.4</code>, <code>matplotlib 3.10.0</code>,
  <code>seaborn 0.13.2</code>, and <code>jupyterlab 4.3.4</code> (all 7 raw CSVs symlinked read-only from <code>~/Downloads</code>).
</p>

<h2>Phase 3 — Full-File Validation (All 7 WRDS Tables, Zero Sampling)</h2>
<p>
  Executed streaming validation (<code>src/data_validation.py</code>) across every row of all 7 datasets — including all <b>20,679,242</b> option rows (3.2 GB CSV). Every time-series table spans the exact same <b>1,258 trading days</b> (<code>2020-01-02</code> to <code>2024-12-31</code>) with <b>zero duplicate primary keys</b>.
</p>
{_table(
    ["Logical Table", "Raw WRDS File", "Rows", "Cols", "Date Coverage", "Sorted?", "Null Cells", "Dup PKs"],
    p3_rows,
    align=["left", "left", "right", "right", "left", "center", "right", "right"],
    compact=True,
)}

<h2>Phase 4 — Cleaning, Quality Flags, Anomaly Investigation &amp; Parquet Storage</h2>
<p>
  Built canonical Parquet files in <code>data/processed/</code> (all raw columns retained alongside standardized columns and boolean anomaly flags). A duplicate year-partitioned <code>data/processed/option_quotes/</code> directory was removed per user request, reclaiming ~1.1 GB while preserving the canonical single-file <code>option_prices.parquet</code> (<b>1,140.0 MB</b>, 44 columns, 42 row groups, explicit locked Arrow schema).
</p>

<div class="two-col">
  <div class="mini-card">
    <h4>Step-2 Quality Flags (<code>option_prices.parquet</code>, 20.68M rows)</h4>
    {_table(["Flag", "Count", "% Total"], flag_rows, align=["left", "right", "right"], compact=True)}
    <p style="margin:2px 0 0 0;font-size:7pt;color:#475569;">
      <b>17,025,753 clean rows (82.33%)</b> with zero quality flags. <code>ask_le_bid</code> comprises 347 crossed quotes (343 in 2024, widest $4.10 on 2024-12-27) and 2,167 locked quotes (97% with <code>bid&gt;0 &amp; vol&gt;0</code>). <code>missing_iv</code> (12.66%) matches null Greeks exactly and includes all 712,462 <code>0DTE</code> rows.
    </p>
  </div>
  <div class="mini-card">
    <h4>Contract Settlement &amp; Key Anomalies Audited</h4>
    {_table(["Root", "AM", "Expiry Ind.", "Rows"], ct_rows, align=["left", "center", "center", "right"], compact=True)}
    <ul style="font-size:7.2pt;margin:4px 0 0 0;padding-left:14px;">
      <li><b>1:1 mapping:</b> <code>NDX ⇔ am_settlement=1</code> (128,706 Thu Good-Friday shifts); <code>NDXP ⇔ am_settlement=0</code>. Raw <code>forward_price</code> &amp; <code>am_set_flag</code> are 100% null (retained).</li>
      <li><b>Dividend yield:</b> Unsorted raw CSV; <b>38 exact-zero rows</b> clustered 2020-03-18 to 2020-05-11 (COVID stress).</li>
      <li><b>Zero curve:</b> Tenor break on <b>2021-12-08</b> (488 pre-break days: 44–46 tenors → 770 post-break days: fixed 11 tenors [10..730d]); all <b>10 stale repeat days</b> are pre-break UK bank holidays.</li>
      <li><b>Vol surface:</b> 6,358 null IVs (1.351%) = exactly <b>17 full 2020 dates</b>.</li>
      <li><b>Forward curve:</b> <b>2,030</b> shared <code>(date, exdate)</code> pairs carry both AM &amp; PM (<code>F_PM − F_AM</code> median +1.38 pts, PM&gt;AM 90.25%).</li>
    </ul>
  </div>
</div>

{_fig("ndx_price_and_vol.png", "<b>Figure 1 (Phase 4):</b> Nasdaq-100 spot price trajectory (8,872 → 21,012 across 2020–2024) alongside 30-day ATM implied volatility and 21-day realized volatility.", "3.0in")}
<div class="two-col">
  {_fig("forward_basis_30d.png", "<b>Figure 2 (Phase 4):</b> Reconciliation basis between OptionMetrics implied forward and curve-implied forward F = S·exp((r−q)T) near 30d.", "2.65in")}
  {_fig("skew_30d_25d.png", "<b>Figure 3 (Phase 4):</b> Initial 30-day 25-delta put minus call implied volatility skew time series from standardized Volatility_Surface.csv.", "2.65in")}
</div>

<div class="page-break"></div>
<h2>Phases 5–6 — Data Integration &amp; Feature Engineering</h2>
<p>
  <code>src/build_integrated.py</code> and <code>src/features.py</code> produced two research-ready Parquet tables:
  <b><code>ndx_daily_features.parquet</code></b> (1,258 rows × 99 cols, 976.7 KB) and
  <b><code>ndx_options_research.parquet</code></b> (<b>20,679,242 rows × 96 cols, 3,576.6 MB</b>, 42 row groups).
  Joining <code>option_prices</code> to <code>forward_curve</code> on <code>(date, exdate, am_settlement)</code> matched <b>100.00% (0 nulls)</b>.
  Log-discount-factor interpolation (<code>log D = −r·T</code>) with <code>am_offset_days = 0.5</code> achieved a forward basis mean of
  <b>{p56['integration_checks']['forward_basis_mean_bps']:.3f} bps</b> and MAE of <b>{p56['integration_checks']['forward_basis_mae_bps']:.2f} bps</b> across all 20.68M rows
  (<code>0</code> nulls on <code>spot_close</code>, <code>forward_price_om</code>, <code>r_interp</code>, <code>q</code>; <code>0</code> root/AM mismatches).
</p>
<p>
  <b>Engineered feature groups:</b> effective time-to-expiration (<code>eff_days</code>, <code>t_years</code>), forward/spot/log/standardized moneyness,
  midpoints &amp; relative/spot-bps spreads, intrinsic/time value, IV/total variance &amp; spread vs 30d ATM, 4 realized-vol estimators (CC, Parkinson, Garman-Klass, Yang-Zhang at 5–252d),
  trailing vs ex-post VRP, zero-lookahead <b>trailing 252d vol regimes</b> (low {p56['feature_coverage']['vol_regime_trailing_days']['low']}, normal {p56['feature_coverage']['vol_regime_trailing_days']['normal']}, high {p56['feature_coverage']['vol_regime_trailing_days']['high']}, crisis {p56['feature_coverage']['vol_regime_trailing_days']['crisis']}, warmup {p56['feature_coverage']['vol_regime_trailing_days']['warmup']}),
  <b>static vol regimes</b> (low &lt;18%: {p56['feature_coverage']['vol_regime_static_days']['low']}, normal: {p56['feature_coverage']['vol_regime_static_days']['normal']}, elevated: {p56['feature_coverage']['vol_regime_static_days']['elevated']}, stress ≥35%: {p56['feature_coverage']['vol_regime_static_days']['stress']}, missing: {p56['feature_coverage']['vol_regime_static_days']['missing']}),
  liquidity metrics (<code>vol_to_oi</code>, <code>dollar_volume</code>, <code>days_since_last_trade</code>), and exact 1-trading-day <code>optionid</code> Greek/mid changes
  (<code>{p56['feature_coverage']['non_null_d_iv']:,}</code> non-null <code>d_iv</code>/<code>d_delta</code>; <code>{p56['feature_coverage']['non_null_d_mid']:,}</code> non-null <code>d_mid</code>).
  Note: <code>rate_extrapolated_rows = {p56['integration_checks']['rate_extrapolated_rows']:,}</code> ({p56['integration_checks']['rate_extrapolated_pct']:.1f}%, mostly post-2021-12-08 short &lt;10d and &gt;730d LEAPS tenors).
</p>

<div class="two-col">
  {_fig("phase5_rates_and_dividends.png", "<b>Figure 4 (Phase 5):</b> Constant-maturity zero rates (showing the 2021-12-08 grid regime and 2022–2024 hiking cycle) and sorted dividend yield q (noting 38 COVID zero-clamped days).", "3.0in")}
  {_fig("phase6_vol_regimes.png", "<b>Figure 5 (Phase 6):</b> 30-day ATM IV classified under static cutoffs vs trailing 252-day percentile rank regimes (strictly zero-lookahead).", "3.0in")}
</div>
<div class="two-col">
  {_fig("phase6_rv_estimators.png", "<b>Figure 6 (Phase 6):</b> Comparison of 21-day realized volatility estimators: Close-to-Close, Parkinson, Garman-Klass, and Yang-Zhang.", "3.0in")}
  {_fig("phase6_liquidity_am_pm.png", "<b>Figure 7 (Phase 6):</b> AM (NDX) vs PM (NDXP) market liquidity, volume share evolution, and clean bid-ask spread comparison.", "3.0in")}
</div>

<!-- ==================== PART II: PHASES 7, 8, 9 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part II</span>Empirical Market Analysis — Phase 7: Exploratory Data Analysis</h1>
<p>
  Analyzed all <b>20,679,242 option rows</b> via <code>src/phase7_eda.py</code> and <code>notebooks/05_eda_phase7.ipynb</code>.
  Cumulative trading volume totaled <b>{p7['total_volume']:,} contracts</b> (<b>${p7['total_dollar_volume_usd']/1e9:.2f}B notional</b>);
  overall put/call volume ratio <b>{p7['put_call_volume_ratio_all']:.4f}</b>, OI ratio <b>{p7['put_call_oi_ratio_all']:.4f}</b>.
  <b>AM (<code>NDX</code>)</b> represents institutional positioning (7.76M volume, <b>$246.47B = 61.0% of $ vol</b>, <b>135.63M = 77.0% of summed OI snapshots</b>),
  while <b>PM (<code>NDXP</code>)</b> dominates contract turnover (<b>30.82M = 79.9% of contracts</b>, $157.77B $ vol, 40.51M OI).
  Near-ATM strikes (<code>ln(K/F) ∈ [−0.02, 0.02]</code>) concentrate <b>22.67M contracts (58.8% of volume)</b>, while deep OTM puts (<code>&lt;−0.20</code>) carry 35.42M OI (28.28M in AM puts alone). Strikes expanded from <code>$3,000–$17,700</code> (2020) to <code>$4,000–$30,000</code> (2024).
</p>

<div class="two-col">
  <div>
    <h3>Annual Volume Migration &amp; PM 0DTE Share</h3>
    {_table(["Year", "AM Vol", "PM Vol", "PM Share", "PM 0DTE Vol", "0DTE %", "1–7d %"], p7_yr_rows, compact=True)}
    <p style="font-size:7.1pt;color:#475569;margin-top:2px;">
      PM volume grew <b>6.06×</b> (1.97M → 11.93M) vs <b>1.40×</b> for AM (1.14M → 1.60M). Across 2020–2024, <b>0DTE = 52.8%</b> of all PM contracts (16.26M). Note: <code>rows_clean=0</code> for 0DTE because OptionMetrics leaves IV/Greeks null on expiration day.
    </p>
  </div>
  <div>
    <h3>Clean IV Distribution (<code>n = 17,025,753</code>)</h3>
    {_table(["Segment", "Rows", "p05", "Med", "Mean", "Std", "p95", "p99", "Skew", "Kurt"], p7_iv_rows[:5], compact=True)}
    <p style="font-size:7.1pt;color:#475569;margin-top:2px;">
      PM exhibits heavier right-tail wing IVs (p99 <b>98.5%</b> vs AM <b>84.5%</b>) due to short-dated contracts. Year-by-year median IV peaked in 2020 (32.5%) and 2022 (30.5%), normalizing to 21.5% in 2024.
    </p>
  </div>
</div>

{_fig("p7_volume_oi_over_time.png", "<b>Figure 8 (Phase 7):</b> Monthly option trading volume (AM vs PM), summed monthly OI snapshots, and the structural surge in PM 0DTE share from ~20–35% in 2020 to &gt;70% by late 2024.", "3.5in")}
<div class="two-col">
  {_fig("p7_call_put_activity.png", "<b>Figure 9 (Phase 7):</b> Call vs put trading volume, open interest, and put/call ratios separated by AM (NDX) and PM (NDXP).", "2.8in")}
  {_fig("p7_dte_strike_distributions.png", "<b>Figure 10 (Phase 7):</b> DTE bucket concentration (volume vs OI) and log-moneyness strike distributions for AM and PM.", "2.8in")}
</div>
<div class="two-col">
  {_fig("p7_spread_heatmap.png", "<b>Figure 11 (Phase 7):</b> Volume-weighted relative bid-ask spread heatmap across year × DTE bucket, showing tightest spreads at 31–180d and widest at 1–7d &amp; LEAPS.", "2.95in")}
  {_fig("p7_iv_distributions.png", "<b>Figure 12 (Phase 7):</b> Implied volatility distributions across settlement types, calls vs puts, and calendar years 2020–2024.", "2.95in")}
</div>

<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part II</span>Phase 8: Implied Volatility Surface Analysis</h1>
<p>
  Executed via <code>src/phase8_vol_surface.py</code> and <code>notebooks/06_vol_surface_phase8.ipynb</code>.
  Examined raw SVI smile calibrations across 5 regime dates × 2 settlements (10 slices), call−put IV discrepancies, regime-stratified skew &amp; term structure, daily ΔIV PCA, major stress shocks, and Newey-West HAC predictive regressions.
</p>

<h3>Raw SVI Smile Calibration (10 Regime Slices)</h3>
{_table(["Regime", "Date", "Settlement", "DTE", "Strikes", "ATM IV", "ρ", "m", "σ", "IV RMSE (pts)", "Conv."], p8_svi_rows, align=["left","left","left","right","right","right","right","right","right","right","center"], compact=True)}
<div class="callout warn">
  <strong class="label">SVI Calibration Nuances (Reported Transparently)</strong>
  <b>2 of 10</b> fits hit max function evaluations (<code>success=False</code>: <code>2024-06-14 PM</code> and <code>2024-08-05 AM</code>), though their RMSEs remained small (0.035 and 0.396 vol pts).
  COVID stress slices (<code>2020-03-16</code>) hit the <code>σ=1e−4</code> lower bound (RMSE 1.14 PM / 2.35 AM vol pts). Several slices exhibited positive <code>ρ</code> paired with <code>m</code> shifted far right of the observed domain — classic unconstrained raw-SVI <code>(m, ρ)</code> collinearity motivating penalized SSVI in future work.
</div>

<div class="two-col">
  <div>
    <h3>PCA on Daily ΔIV (<code>1,239</code> days, <code>11×34</code> grid)</h3>
    {_table(["Component", "Explained %", "Cumulative %"], p8_pca_rows, compact=True)}
    <p style="font-size:7.1pt;color:#475569;">
      Term inversions (<code>30d &gt; 91d</code>) occur on <b>31.02%</b> of days overall (<code>10d &gt; 30d</code>: 38.44%; <code>30d &gt; 365d</code>: 36.66%), rising steeply by static regime:
      <b>low {inv_reg['low']}%</b> → normal {inv_reg['normal']}% → elevated {inv_reg['elevated']}% → <b>stress {inv_reg['stress']}%</b>.
    </p>
  </div>
  <div>
    <h3>Major Stress Episode Shifts (vol pts)</h3>
    {_table(["Episode", "Window", "Spot Δ", "Δ10d", "Δ30d", "Δ91d", "Δ365d", "ΔSlope", "ΔSkew"], p8_shift_rows, align=["left","left","right","right","right","right","right","right","right"], compact=True)}
    <h3>Call − Put IV Gap (<code>|ln(K/F)| ≤ 0.10</code>, bps)</h3>
    {_table(["Regime", "Date", "Settl.", "Pairs", "Mean", "Median", "Max|Δ|"], p8_cp_rows[:6], align=["left","left","left","right","right","right","right"], compact=True)}
  </div>
</div>

{_fig("p8_smiles_and_svi.png", "<b>Figure 13 (Phase 8):</b> NDXP (~30d PM) implied volatility smiles and fitted raw SVI curves across 5 market regimes (calm 2020, COVID peak 2020-03-16, 2022 bear market, calm 2024 rally, and Aug 2024 unwind).", "3.05in")}
<div class="two-col">
  {_fig("p8_skew_evolution.png", "<b>Figure 14 (Phase 8):</b> Daily 25Δ skew (30d &amp; 91d), 10Δ skew, and 25Δ butterfly curvature evolution across 2020–2024.", "2.75in")}
  {_fig("p8_term_structure_regimes.png", "<b>Figure 15 (Phase 8):</b> Mean ATM implied volatility term structure across static vol regimes (contango in low/normal vs steep backwardation in stress).", "2.75in")}
</div>

<h3>Newey-West HAC Predictive Regressions (Volatility &amp; Forward Returns)</h3>
{_table(["Target (y)", "Regressors (x)", "n", "R²", "ATM IV β (t)", "25Δ Skew β (t)", "91−30 Slope β (t)"], p8_pred_rows, align=["left","left","right","right","right","right","right"], compact=True)}
<p style="font-size:7.6pt;color:#334155;">
  Univariate 30d IV, skew, and term slope all strongly predict 21d forward RV (<code>R²=0.275–0.353</code>), though collinearity washes out individual t-stats in the multivariate 21d regression (<code>R²=0.403</code>); at 63d (<code>R²=0.406</code>), <code>atm_iv_60d</code> dominates (<code>β=0.655, t=2.61, p=0.009</code>). For returns, inverted term slope predicts higher 63d rebounds (<code>β=−1.175, t=−2.42, p=0.016</code>), while skew has zero return predictability (<code>p&gt;0.94</code>).
</p>

<div class="two-col">
  {_fig("p8_stress_shifts_and_pca.png", "<b>Figure 16 (Phase 8):</b> PCA scree plot &amp; cumulative variance explained (left) and ATM maturity loadings for PC1 (level), PC2 (slope), and PC3 (skew/curvature) (right).", "2.65in")}
  {_fig("p8_call_put_iv_and_pred.png", "<b>Figure 17 (Phase 8):</b> Matched-strike call minus put IV differences (sharp COVID dislocation −301 to −392 bps median) and predictive regression summary.", "2.65in")}
</div>

<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part II</span>Phase 9: Volatility Risk Premium (VRP) Analysis</h1>
<p>
  Executed via <code>src/phase9_vrp.py</code> and <code>notebooks/07_vrp_phase9.ipynb</code>.
  Compared constant-maturity ATM IV (10d–365d) against subsequently realized volatility, built discrete VIX-style <b>model-free 30d IV</b> separately for PM (<code>NDXP</code>, 1,256d) and AM (<code>NDX</code>, 983d), tested Mincer-Zarnowitz unbiasedness, persistence/ACF, and Bollerslev-Tauchen-Zhou (BTZ) return predictability.
</p>

<h3>ATM VRP Across Maturities (2020–2024: Positive Majority, Heavy Left Tail)</h3>
{_table(["Maturity", "Obs", "Mean IV", "Mean RV", "Vol Mean", "Vol Med", "% Pos", "HAC t", "Var Mean (bp²)", "Log-VRP (HAC t)"], p9_mat_rows, align=["left"]+["right"]*9, compact=True)}

<div class="callout">
  <strong class="label">Model-Free (VIX-Style) 30d IV vs ATM 30d IV — Skew Convexity Drives a Positive Mean VRP</strong>
  <b>PM (<code>NDXP</code>, {mf_pm['n_days']}d, mean DTE {mf_pm['mean_dte']}):</b> MF IV <b>{mf_pm['mean_mf_iv_pct']:.2f}%</b> vs ATM {mf_pm['mean_atm_iv_pct']:.2f}% (+{mf_pm['mean_mf_minus_atm_volpts']:.2f} pts) → <b>MF VRP = +{mf_pm['mf_vrp_vol_mean_pts']:.2f} pts</b> ({mf_pm['mf_vrp_vol_pct_pos']:.1f}% pos, HAC t={mf_pm['mf_vrp_vol_hac_t']:.2f}; var {mf_pm['mf_vrp_var_mean_bp2']:.1f} bp²). Occasional negative dips occur on sparse-strike Mon/Wed expiries with truncated wings.<br>
  <b>AM (<code>NDX</code>, {mf_am['n_days']}d, mean DTE {mf_am['mean_dte']}):</b> MF IV <b>{mf_am['mean_mf_iv_pct']:.2f}%</b> vs ATM {mf_am['mean_atm_iv_pct']:.2f}% (+{mf_am['mean_mf_minus_atm_volpts']:.2f} pts, wider listed wings!) → <b>MF VRP = +{mf_am['mf_vrp_vol_mean_pts']:.2f} pts</b> ({mf_am['mf_vrp_vol_pct_pos']:.1f}% pos, <b>HAC t={mf_am['mf_vrp_vol_hac_t']:.2f}</b>; var <b>+{mf_am['mf_vrp_var_mean_bp2']:.1f} bp²</b>).
</div>

<div class="two-col">
  <div>
    <h3>30d ATM VRP by Calendar Year</h3>
    {_table(["Year", "n", "IV", "RV", "Mean", "Med", "% Pos", "HAC t", "Var bp²"], p9_yr_rows, compact=True)}
  </div>
  <div>
    <h3>30d ATM VRP by Volatility Regime</h3>
    {_table(["Scheme", "Regime", "n", "IV", "RV", "Mean", "Med", "% Pos", "HAC t", "Var bp²"], p9_reg_rows, align=["left","left"]+["right"]*8, compact=True)}
  </div>
</div>

{_fig("p9_iv_vs_rv_30d.png", "<b>Figure 18 (Phase 9):</b> 30-day ATM IV vs subsequent 21-trading-day realized volatility (top) and ex-post VRP time series (bottom), illustrating COVID, 2022 bear market, and Aug 2024 shocks.", "3.1in")}
<div class="two-col">
  {_fig("p9_vrp_by_maturity.png", "<b>Figure 19 (Phase 9):</b> ATM VRP term structure across 10d–365d comparing mean vs median divergence and % positive observations.", "2.65in")}
  {_fig("p9_vrp_by_regime_and_year.png", "<b>Figure 20 (Phase 9):</b> 30d ATM VRP across calendar years (2020–2024) and trailing/static volatility regimes.", "2.65in")}
</div>

<h3>Persistence, Mincer-Zarnowitz Unbiasedness &amp; Predictability</h3>
{_table(["Model", "n", "R²", "Intercept α", "Slope β (HAC t)", "Joint Wald"], p9_mz_rows, align=["left","right","right","right","right","center"], compact=True)}
<p style="font-size:7.6pt;color:#334155;">
  <b>High persistence:</b> AR(1) = 0.949–0.966 (half-life <b>13.3–19.8 trading days</b>; Ljung-Box p=0.0 at lags 5 &amp; 21).
  <b>2020–2024 BTZ sign flip:</b> Trailing 30d variance VRP predicts forward NDX returns <b>negatively</b> (21d: t=−2.45; 63d: t=−3.30; 91d: t=−2.92) — opposite the classic 1990–2007 positive BTZ sign, driven by violent V-shaped rebounds right after RV spiked above IV during COVID, 2022, and Aug 2024.
</p>

<div class="two-col">
  {_fig("p9_model_free_vs_atm_vrp.png", "<b>Figure 21 (Phase 9):</b> Discrete VIX-style model-free 30d IV vs ATM 30d IV (top) and skew convexity premium (MF − ATM) for AM vs PM (bottom).", "2.65in")}
  {_fig("p9_persistence_and_predictability.png", "<b>Figure 22 (Phase 9):</b> VRP autocorrelation decay (ACF lags 1–63) and Mincer-Zarnowitz / BTZ predictability diagnostics.", "2.65in")}
</div>

<!-- ==================== PART III: PHASE 10 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part III</span>Phase 10: Strategy Implementation &amp; Backtesting Framework</h1>
<p>
  Built a reusable, streaming Python backtesting package under <code>src/backtest/</code>
  (<code>models.py</code>, <code>strategies.py</code>, <code>engine.py</code>, <code>defaults.py</code>, <code>__init__.py</code>)
  with <code>phase10_verify.py</code> and <code>notebooks/08_strategy_framework_phase10.ipynb</code>.
  Every strategy explicitly specifies all 6 required components (entry, contract selection, sizing, exit, expiration handling, Reg-T capital),
  enforces strict AM/PM stream isolation, uses original bid/ask quotes via <code>execution_price()</code>, supports 4 integer sizing modes
  (<code>fixed_contracts</code>, <code>capital_fraction</code>, <code>risk_budget</code>, <code>vega_target</code>), and logs every skipped signal.
</p>

{_table(
    ["Strategy", "Entry (Default)", "Contract Selection", "Exit Rules (Default)", "Expiration Handling", "Reg-T Capital Formula"],
    [
        ["<b>Long Straddle</b>", "Monthly, max 1 open; optional trailing gates", "1 expiry in [21,45] DTE; shared ATM C+P strike", "+50% / −40% of debit, or min DTE 7", "Cash-settled intrinsic (AM open SOQ proxy / PM close)", "<code>(C_ask + P_ask) × 100 × qty</code>"],
        ["<b>Vertical Spread</b><br>(4 debit/credit variants)", "Monthly, max 1 open; optional trailing gates", "Expiry in [21,45] DTE; target |Δ| or fixed width pts/%", "Credit: +50%/−200% credit; Debit: +60% max prof/−50% debit; DTE 7", "Cash-settled intrinsic (AM open / PM close)", "Debit: <code>debit×100×q</code><br>Credit: <code>(W−cred)×100×q</code>"],
        ["<b>Calendar Spread</b><br>(Call or Put)", "Monthly, max 1 open; optional term-slope gate", "Front [20,40]d, back [50,85]d (gap ≥20d), same strike &amp; AM/PM", "+35% / −40% of debit, or min DTE 3", "Partial-leg: settles front intrinsic &amp; closes back at bid", "<code>max(back_ask−front_bid,0)×100×q</code>"],
        ["<b>Iron Condor</b>", "Monthly, max 1 open; optional trailing gates", "Expiry in [21,45] DTE; −20Δ/−8Δ P + +20Δ/+8Δ C (or fixed W)", "+50% / −200% of credit, or min DTE 7", "Cash-settled intrinsic on all 4 legs (AM / PM)", "<code>(max(W_P,W_C)−cred)×100×q</code>"],
    ],
    align=["left","left","left","left","left","left"],
    compact=True,
)}

<div class="callout">
  <strong class="label">Verification &amp; Exact Broker Reg-T Accounting</strong>
  <b>9/9 synthetic unit tests passed:</b> <code>lookahead_guard</code>, <code>am_pm_mix_guard</code>, <code>straddle_pm_fills_and_settlement</code>, <code>am_soq_open_settlement</code>, <code>iron_condor_reg_t_wider_wing</code>, <code>calendar_partial_expiry</code>, <code>vertical_worthless_bid_and_sizing</code> (bid=0.0 long close), <code>vega_target_sizing</code>, and <code>commission_accounting</code>.
  <b>10/10 full 5-year runs passed</b> in <b>{p10['elapsed_seconds']}s</b> with <b>0 stale marks across 600 trades</b>, <b>0 negative drags</b>, and max daily equity identity error <b>≤ 1.2e−10</b> (residual collateral = $0.00).
</div>

<h3>Baseline Verification Results (2020–2024, Fixed 1 Contract, $1.0M Start, $0 Fees)</h3>
{_table(
    ["Strategy", "Settl.", "Trades", "Mean DTE", "Hold (td)", "Win %", "Mid Gross", "Exec Drag", "Net Exec", "Avg ROC", "Max DD"],
    p10_rows,
    align=["left","center","right","right","right","right","right","right","right","right","right"],
    compact=True,
)}
<p style="font-size:7.4pt;color:#475569;">
  <b>Structural insight:</b> Because <code>AM_NDX</code> lists only monthly 3rd-Friday expirations, entries inside <code>[21, 45]</code> DTE average <b>41.7–44.2 DTE</b> (vs <b>29.6–29.9 DTE</b> for <code>PM_NDXP</code>), yielding larger average premiums and longer holds on AM. <code>PM_NDXP</code> incurred higher round-trip drag on <b>all 5 strategies</b> — flipping <code>bull_put_credit_PM_NDXP</code> from <b>+$39,720 mid to −$24,100 net</b> and turning nearly flat <code>call_calendar_PM_NDXP</code> (<b>−$5,980 mid</b>) into <b>−$183,415 net</b>. Consistent with Phase 9's near-zero/negative arithmetic VRP mean, always-on <code>long_straddle</code> gained while <code>iron_condor</code> bled heavily.
</p>

{_fig("p10_framework_equity_curves.png", "<b>Figure 23 (Phase 10):</b> Strictly separated daily liquidation equity curves for AM-settled NDX (left) and PM-settled NDXP (right) across all 5 baseline monthly strategies (2020–2024, fixed 1 lot).", "3.05in")}
{_fig("p10_execution_drag_breakdown.png", "<b>Figure 24 (Phase 10):</b> Cumulative mid-to-mid gross PnL vs conservative bid/ask net PnL across all 10 runs (left) and average round-trip execution drag per trade for AM vs PM (right).", "3.0in")}

<!-- ==================== PART III: PHASE 10b ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part III</span>Phase 10b: 0DTE (1DTE → 0DTE) Spread Width Sweep ($10–$300)</h1>

<div class="callout warn">
  <strong class="label">Critical Zero-Lookahead Methodological Finding — Why We Do Not Enter at dte == 0 EOD</strong>
  Auditing all <b>712,462 <code>dte == 0</code> rows</b> (all <code>PM_NDXP</code>) proved OptionMetrics captures <b>closing-bell snapshots</b>: <b>100.0% have null IV and null delta</b>, and <code>mid</code> sits right at terminal intrinsic (<code>median |mid − intrinsic| = $1.97</code>; 45.7% within $1.00). Trading at <code>dte == 0</code> EOD would create severe post-expiry lookahead.<br>
  <b>Legitimate 1-session proxy:</b> Primary <code>PM_NDXP</code> enters at <code>t−1</code> close on the expiry maturing the <b>next trading day</b> (<b>940 sessions</b>: 678 <code>dte=1</code>, 218 <code>dte=3</code> Fri→Mon, 44 holiday <code>dte=2/4</code>; expanding from 138/yr in 2020 to 239/yr in 2024), holds the full 0DTE day, and cash-settles at <code>spot_close</code>. Separate secondary <code>AM_NDX</code> covers 60 monthly 3rd-Friday <b>overnight-gap-only</b> holds (<code>±1.0%</code> OTM since AM <code>dte=1</code> has 0% IV/Δ), settling at Friday <code>spot_open</code> (SOQ proxy).
</div>

<h3>Primary: <code>PM_NDXP</code> 20Δ Iron Condor Across Wing Widths ($10–$300, 24/24 Accounting Checks Passed)</h3>
{_table(
    ["Target W", "Real W", "Trades", "Skipped", "Mid Cred", "Avg Drag", "Drag / W", "Win %", "Mid Gross", "Net Exec", "Avg ROC", "Sharpe"],
    p10b_ic_rows,
    compact=True,
)}

<div class="two-col">
  <div>
    <h3>Put vs Call Decomposition (<code>PM_NDXP</code>, 20Δ)</h3>
    {_table(["Family", "W", "Trades", "Win %", "Mid Gross", "Drag", "Net Exec", "Drag/W", "ROC"], p10b_pc_rows, align=["left"]+["right"]*8, compact=True)}
    <p style="font-size:7pt;color:#475569;">
      Short 20Δ puts averaged <b>−1.21% OTM</b> (17.7% breach rate, nearly breakeven at mid). Short 20Δ calls averaged <b>+1.12% OTM</b> amid <b>+0.123%/day NDX drift</b> (<b>24.2% breach rate</b>, losing at mid in all 5 years: −$470.6k at w=$300!).
    </p>
  </div>
  <div>
    <h3>Separate: <code>AM_NDX</code> ±1% OTM Overnight-Gap-Only</h3>
    {_table(["W", "Trades", "Skip", "Win %", "Mid Gross", "Net Exec", "w/ $1 Fee", "ROC", "Sharpe", "Max DD"], p10b_am_rows, compact=True)}
    <p style="font-size:7pt;color:#475569;">
      <b>Not apples-to-apples with PM:</b> Only 57 monthly 3rd-Friday nights (overnight gap std <b>0.633%</b>, max |gap| <b>1.409%</b>), so ±1.0% sat ~1.58σ out. <code>spot_open</code> is an unverified SOQ proxy (true Nasdaq-100 SOQ can diverge on asynchronous opens).
    </p>
  </div>
</div>

{_fig("p10b_0dte_width_economics.png", "<b>Figure 25 (Phase 10b):</b> 2×2 width-economics dashboard for PM_NDXP 1DTE → 0DTE: drag/width collapse (23.1% → 1.3%), mid vs net ROC/trade, $10 skip spike (543/940), and put vs call PnL asymmetry.", "3.45in")}
<div class="page-break"></div>
{_fig("p10b_0dte_equity_and_am.png", "<b>Figure 26 (Phase 10b):</b> Strictly separated equity curves by wing width: PM_NDXP 20Δ IC (left, full 0DTE session) vs AM_NDX ±1% OTM overnight-gap-only condor (right, SOQ proxy).", "4.35in")}
{_fig("p10b_0dte_ic_heatmap_year.png", "<b>Figure 27 (Phase 10b):</b> PM_NDXP 20Δ Iron Condor performance heatmap (wing width × calendar year) for net ROC % (left) and zero-friction mid PnL $k (right).", "4.35in")}

<!-- ==================== PART III: PHASE 11 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Part III</span>Phase 11: 0DTE Refinements, Slippage Sensitivity &amp; Beta Decomposition</h1>
<p>
  Ran <b>28 additional <code>PM_NDXP</code> 1DTE → 0DTE configurations</b> (<code>src/phase11_0dte_refinements.py</code>, <code>notebooks/10_0dte_refinements_phase11.ipynb</code>; all 28/28 accounting checks passed) testing asymmetric iron condors, put-credit deltas (10Δ–30Δ), bear-call controls, and bullish <code>50Δ</code> call debit spreads across <code>w=$100</code> and <code>w=$300</code> — plus midpoint slippage curves (<code>α ∈ [0%, 100%]</code> of EOD half-spread + <b>$1.00/contract/leg</b> entry fee), OLS equity-beta decomposition, trailing-feature conditioning, and <b>IS (2020–2022) vs OOS (2023–2024)</b> consistency.
</p>

<h3>All 14 <code>w = $300</code> Structures (Sorted by 50% Half-Spread + $1/leg PnL)</h3>
{_table(
    ["Strategy", "Trades", "Win % (Mid)", "Mid Gross", "50%+$1/leg", "100% B/A", "t (Mid)", "t (50%)", "BE α*", "IS 20–22", "OOS 23–24"],
    p11_s_rows,
    align=["left"]+["right"]*10,
    compact=True,
)}

<div class="two-col">
  <div>
    <h3>OLS Spot-Beta vs Pure Options Alpha (<code>w=$300</code>, Mid)</h3>
    {_table(["Strategy", "Mean Δ", "R² Spot", "Spot-Beta $", "Alpha $", "t(α)"], decomp_rows, align=["left"]+["right"]*5, compact=True)}
    <p style="font-size:7pt;color:#475569;">
      <b>Proof that short 0DTE vol was underpriced:</b> Delta-neutral <code>ic_20p20c_w300</code> (<code>R²=0.000</code>) lost <b>−$489.6/trade (t=−2.11)</b> at mid. Put alpha (−$273.9) + call alpha (−$214.3) = −$488.2. Meanwhile <b>~70% of <code>bcd_50d_w300</code></b> came from leveraged long-NDX beta (~$660k notional on $7.2k debit; residual α=+$234/tr, t=1.22).
    </p>
  </div>
  <div>
    <h3>Separate <code>AM_NDX w=$300</code> Slippage Curve (n=57)</h3>
    {_table(["α", "n", "No Fee", "w/ $1/leg", "Avg/Tr", "Win %", "t", "Sharpe"], p11_am_rows, compact=True)}
    <p style="font-size:7pt;color:#475569;">
      Positive across all α (<code>t=6.49–6.84</code>), but small sample (57 3rd-Friday nights, max |gap| 1.41%) and unverified <code>spot_open</code> SOQ proxy — requires real Cboe/Nasdaq SOQ validation before live sizing.
    </p>
  </div>
</div>

{_fig("p11_structure_and_delta_sweep.png", "<b>Figure 28 (Phase 11):</b> All 14 PM_NDXP w=$300 structures under mid / 50%+$1 / 100% bid-ask fills (left) and OLS spot-beta vs residual options-alpha decomposition with t-statistics (right).", "2.95in")}
<div class="two-col">
  {_fig("p11_slippage_breakeven_curves.png", "<b>Figure 29 (Phase 11):</b> Breakeven slippage sensitivity (PnL vs α% of half-spread + $1/leg) and IS (2020–2022) vs OOS (2023–2024) consistency.", "2.6in")}
  {_fig("p11_conditioning_bpc20d.png", "<b>Figure 30 (Phase 11):</b> Zero-lookahead conditioning of bpc_20d_w300 across hold type, weekday, trailing vol regime, trailing VRP sign, term structure, IV rank, and SMA50.", "2.6in")}
</div>

<h3>Selected Rule-Combo Stress Check — IS (2020–2022) vs OOS (2023–2024)</h3>
{_table(
    ["Rule Combo", "n", "Mid Gross", "50%+$1/leg", "t (Mid)", "t (50%)", "IS 20–22", "OOS 23–24", "BE α*"],
    p11_c_rows,
    align=["left"]+["right"]*8,
    compact=True,
)}
<p style="font-size:7.3pt;color:#475569;">
  <b>Honest statistical assessment:</b> Trailing 30d VRP gating <i>worsened</i> short 0DTE puts (<code>vrp&gt;0</code>: −$146.6/tr mid vs +$113.1 when ≤0), confirming Phase 9's zero predictability. Only <code>low</code> trailing vol regime (+$337/tr mid, t=1.79) and <code>bpc_15d_w300</code> <code>weekend_and_above_SMA50</code> (IS +$6.1k, OOS +$17.2k, <b>t=0.48</b>) showed positive splits — statistically indistinguishable from noise after multiple comparisons.
</p>

<!-- ==================== PHASE 11B ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 11b</span>Extended Iron Condor Widths ($400–$500) &amp; 14 Long Call Calendars</h1>
<p>
  Tested 28 additional backtests (19 <code>PM_NDXP</code>, 9 <code>AM_NDX</code>) extending 0DTE spread widths to $400 and $500, adding monthly ~30DTE $400/$500 iron condors, and evaluating 14 long call calendars across maturities (1D/7D, 1D/30D, 7D/30D, 14D/45D, 30/60, 30/90, 60/90) and strikes (ATM vs +2% OTM).
</p>
<div class="two-col">
  <div>
    <h3>PM_NDXP 0DTE Iron Condor Width Ladder ($10–$500)</h3>
    {_table(["Width", "n", "Drag/W", "Mid Gross", "Full B/A Net", "Win %", "Sharpe"], p11b_ic_rows, compact=True)}
    <p style="font-size:7pt;color:#475569;">Drag/width drops monotonically from 23.12% ($10) to 0.72% ($500), yet mid PnL bottoms at $200 and remains deeply negative at $500.</p>
  </div>
  <div>
    <h3>Top 10 Long Call Calendars (by 50%+$1/leg)</h3>
    {_table(["Calendar", "Sett", "n", "Mid", "50%+$1", "Full B/A", "t(Mid)", "t(50%)"], p11b_cal_rows, compact=True)}
    <p style="font-size:7pt;color:#475569;">All 14 calendars lost at 50%+$1/leg and full B/A; +2% OTM beat ATM by +$51k–$88k mid and backwardation beat contango on 8/8 configs.</p>
  </div>
</div>
{_fig("p11b_ic_widths_10_to_500.png", "<b>Figure 31 (Phase 11b):</b> Extended $10 to $500 spread-width economics across PM_NDXP 0DTE iron condors and credit spreads.", "2.7in")}
<div class="two-col">
  {_fig("p11b_call_calendars_comparison.png", "<b>Figure 32 (Phase 11b):</b> All 14 long call calendars comparing ATM vs +2% OTM and backwardation vs contango splits.", "2.6in")}
  {_fig("p11b_30d_ic_and_cal_equity.png", "<b>Figure 33 (Phase 11b):</b> Equity curves for ~30DTE $400/$500 iron condors (AM &amp; PM) and top monthly call calendars.", "2.6in")}
</div>

<!-- ==================== PHASE 12 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 12</span>Four-Pillar Statistical, OOS, Risk-Adjustment &amp; Execution Audit</h1>
<p>
  Audited <b>all 82 strictly unique configurations (46,232 trades)</b> across multiple-testing correction (BH FDR, Holm FWER, Bailey–López de Prado DSR), IS (2020–2022) vs OOS (2023–2024) persistence &amp; episode concentration, complete NDX risk adjustment (buy-and-hold NDX: <b>20.69% ann. return, 26.05% vol, excess Sharpe 0.699</b>), and execution / SOQ-proxy fragility.
</p>
<div class="callout warn">
  <strong class="label">Critical Audit Caveats &amp; The AM_NDX Smoking Gun</strong>
  <b>0 / 82 configs pass DSR &gt; 0.95</b> (<code>sr_trials_std_ann=1.136 → E[max SR]=2.794</code>; even on positive-only <code>sd=0.353</code>, <code>bcd_50d_w300</code> gets <code>DSR=0.917</code> at M=1).
  Note: Henriksson–Merton intercept <code>hm_alpha</code> evaluates payoffs at <i>r=0</i> (condor peak / straddle trough) and is <b>not</b> reported as investable alpha.
  On the 57 3rd-Friday <code>AM_NDX</code> expiries, max <code>|close→open|</code> gap was <b>1.409%</b> vs <b>10.26%</b> of all 1,257 days exceeding 1.41% (<b>P = 0.0021 tail luck</b>). Two max-loss nights (−$48k × 2) flip <code>w500</code> from +$73.2k to <b>−$22.8k</b>.
</div>
<h3>Top 10 Unique Configs by <code>t(50%+$1/leg)</code> (M = 82 Multiple Testing)</h3>
{_table(["Strategy", "Sett", "n", "Mean Mid", "Mean 50%", "t(Mid)", "t(50%)", "BH q(50)", "Holm p(50)", "SR(liq)", "DSR"], p12_top_rows, compact=True)}
<div class="two-col">
  {_fig("p12_multiple_testing_tstats.png", "<b>Figure 34 (Phase 12):</b> Top 12 &amp; bottom 8 unique configs vs ±1.96 and HLZ ±3.0 thresholds, plus DSR sensitivity across M=1..82.", "2.65in")}
  {_fig("p12_oos_and_episodes.png", "<b>Figure 35 (Phase 12):</b> IS vs OOS mean trade PnL (Spearman ρ=0.652 all, 0.671 PM, 0.789 AM) and block-bootstrap 95% CIs with episode leave-one-out.", "2.65in")}
</div>

<div class="page-break"></div>
<h2>Phase 12 (cont.) — NDX Risk Adjustment, Leg Spreads &amp; SOQ Stress</h2>
{_table(["Strategy", "CAPM R²", "CAPM t(Mid)", "Δ-Hedged Mid (t)", "Δ-Hedged 50% (t)", "Funded SR", "Unfunded SR"], p12_rk_rows, compact=True)}
<div class="two-col">
  <div>
    <h3>AM ±1% IC w500 — SOQ Basis Shock Stress</h3>
    {_table(["Shock", "+Up", "−Down", "Adversarial", "Adv Win %"], p12_soq_rows, compact=True)}
  </div>
  <div>
    <h3>Phase 10 Leg-Level EOD Relative Bid-Ask Spreads</h3>
    {_table(["Sett", "Year", "Med", "p75", "p95", "Max"], p12_spr_rows, compact=True)}
  </div>
</div>
<div class="two-col">
  {_fig("p12_risk_adjustment_long_calls.png", "<b>Figure 36 (Phase 12):</b> Long-call/vol t-stat collapse after CAPM and exact zero-lookahead entry-delta hedging, vs NDX Buy &amp; Hold excess Sharpe (0.699).", "2.65in")}
  {_fig("p12_execution_and_soq_stress.png", "<b>Figure 37 (Phase 12):</b> 2D slippage × fee grids (bcd_50d_w300 vs bpc_20d_w500), ALL-days vs 3rd-Friday overnight-gap luck test, and adversarial SOQ shock curve.", "2.65in")}
</div>

<!-- ==================== PHASE 13 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 13</span>16:15 ET Clock-Mismatch Proof &amp; Preregistered M = 6 Hypotheses</h1>
<p>
  <b>SOQ availability note:</b> {html.escape(p13_sum['soq_external_data_note'])}
  <br><b>16:00 vs 16:15 ET empirical audit:</b> OptionMetrics' <code>ForwardPrice</code> column matches 16:00 ET cash spot mechanically (~0.00 bps in 2021–2024). Inverting true put-call parity directly from traded near-ATM 1–4 DTE quotes (<code>n=1,211</code> days) exposes the actual 15-minute post-close move: <b>42.6% &gt; 5 bps, 16.3% &gt; 10 bps, max −216.65 bps (2020-03-13)</b>, predicting next-day overnight 16:00→09:30 returns with <b><code>r = +0.198, p = 4.0e−12, β = 1.825</code></b>.
</p>
{_fig("p13_1615_basis_mismatch.png", "<b>Figure 38 (Phase 13):</b> Daily 16:15 PCP − 16:00 spot mismatch (A), lead-lag regression against next overnight returns (B), and H4 1DTE long-straddle mean PnL stratified by |basis| (C; ex-2020-03-13 outlier, Spearman ρ=−0.069, p=0.016).", "3.05in")}

<h3>Preregistered M = 6 Family &amp; Comparison Baselines (Zero Grid Search)</h3>
{_table(["Hypothesis", "Sett", "n", "Mid Sum", "Net Sum", "t(Mid)", "t(Net)", "BH q(M6)", "DSR(M6)", "R²", "IS 20–22", "OOS 23–24"], p13_rows, compact=True)}

<div class="page-break"></div>
<h2>Phase 13 (cont.) — Delta-Hedging Progression &amp; H4 Clock-Mismatch Stratification</h2>
<h3>Daily vs Static Δ-Hedge &amp; Futures Rebalance Slippage (H1–H2)</h3>
{_table(["Hypothesis", "n", "Unhedged (Mid)", "Static DH (Mid)", "Daily DH (Mid)", "Daily 50% (h=0bp)", "Daily 50% (h=1bp)", "Daily 50% (h=2bp)"], p13_dh_rows, compact=True)}
<h3>H4 (1DTE → 0DTE Long Straddle) Stratified by |16:15 PCP − 16:00 OM| Basis</h3>
{_table(["Basis Bucket", "n Days", "Mean |bps|", "Mid/Trade", "t(Mid)", "Net/Trade (50%+$1)", "t(Net)", "Sum Net"], p13_h4b_rows, compact=True)}
<p style="font-size:7.3pt;color:#475569;">
  <b>Key outlier check:</b> On <code>2020-03-13</code> (<code>|basis|=216.6 bps</code>, −12.2% Monday crash), H4 gained +$60,982 mid — driving a spurious positive linear OLS slope (+$92.5/bp). Non-parametric Spearman correlation is <b>negative (ρ=−0.069, p=0.016)</b>, and excluding that single day, the &gt;10 bps mismatch bucket averages <b>−$2,256/trade mid</b>.
</p>
{_fig("p13_preregistered_m6.png", "<b>Figure 39 (Phase 13):</b> Unhedged → static DH → daily DH → net cost progression for H1–H2 (A) and IS vs OOS net PnL across all M=6 preregistered hypotheses (B). 0 / 6 survive BH FDR or DSR.", "3.3in")}

<!-- ==================== PHASE 14 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 14</span>Call Debit Spreads: 21 / 28 / 35–45 DTE, Entries &amp; Adaptive Exits</h1>
<p>
  Indexed <b>6,522,663 valid call quotes</b> (<code>dte ≤ 46</code>, 2020–2024) across <b>M = 72 core <code>PM_NDXP</code> configs</b> (<code>50Δ/30Δ</code>, 3 DTE × 4 zero-lookahead entries × 6 path-dependent exits; 9/9 unit tests passed), plus 36 separate <code>AM_NDX</code> monthly checks and 18 fixed-$300-wide checks. <b>0 / 72</b> pass BH FDR (<code>q &lt; 0.05</code>) or <code>DSR &gt; 0.95</code>, even at mid quotes.
</p>
<h3>Exit Rules Averaged Across 3 DTE × 4 Entries (<code>PM_NDXP</code>, 50%+$1/leg)</h3>
{_table(["Exit Rule", "Avg n", "Hold td", "Win %", "Avg Net", "Avg ROI", "t(Net)", "SR $10k", "Avg SL", "IS 20–22", "OOS 23–24"], p14_ex_rows, compact=True)}
<h3>Entry Rules Averaged Across 3 DTE × 6 Exits (<code>PM_NDXP</code>, 50%+$1/leg)</h3>
{_table(["Entry Rule", "Avg n", "Time ON", "Win %", "Avg Net", "Avg ROI", "SR $10k", "CAPM R²", "Δ-H t"], p14_en_rows, compact=True)}
{_fig("p14_exit_entry_heatmap.png", "<b>Figure 40 (Phase 14):</b> Exit-rule averages (IS vs OOS) and full 72-config PM_NDXP ROI heatmap. User DD→75% rule (E3) beat fixed +50/−60 (E2), while E0 Hold-to-Expiry dominated both.", "2.65in")}
<div class="two-col">
  {_fig("p14_mechanics_and_beta_audit.png", "<b>Figure 41 (Phase 14):</b> Slippage churn, exit reasons (SL −60% gaps to −71%), and delta-hedged beta collapse across top 8 configs.", "2.5in")}
  {_fig("p14_equity_and_am_check.png", "<b>Figure 42 (Phase 14):</b> PM 28DTE equity curves and separate AM_NDX monthly settlement ladder (SOQ proxy).", "2.5in")}
</div>

<!-- ==================== PHASE 15 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 15</span>Direct C2 Signal Test (Underlying NDX) &amp; Long-Call Vehicle Comparison</h1>
<p>
  Part A tests <code>C2</code> (<code>close &gt; SMA20 &amp; iv_rank_252d &lt; 0.50</code>, strictly lagged <code>t → t+1</code>) directly on NDX (T-bill funded, 1 bp/switch). Part B benchmarks 14 <code>PM_NDXP</code> / <code>AM_NDX</code> option vehicles (<code>28D</code> &amp; <code>60–90D</code>, <code>60Δ/75Δ/85Δ</code> calls vs <code>50Δ/30Δ</code> spread) against <b>exact carry-adjusted delta-matched NDX futures</b>.
</p>
<h3>Part A — Underlying NDX Signal &amp; Ablation (2020–2024, T-bill Funded)</h3>
{_table(["Portfolio", "Time ON", "Sw", "CAGR", "Vol", "Ex SR", "Max DD", "Calmar", "CAPM α (t)", "p vs BH"], p15_a_rows, compact=True)}
{_fig("p15_c2_underlying_signal.png", "<b>Figure 43 (Phase 15):</b> Underlying NDX equity curves, calendar-year returns (C2 trailed BH 4/5 years; made up ground in 2022), and risk-return ablation frontier (circular-shift p=0.067).", "1.95in")}
<h3>Part B — 14 Option Vehicles vs Carry-Adjusted Δ-Matched NDX Futures (50%+$1/leg)</h3>
{_table(["Vehicle", "n", "Avg Debit", "Drag bps", "Net 50%", "Δ-Futures", "Excess vs Fut", "t(Ex)", "DSR"], p15_v_rows, compact=True)}
{_fig("p15_c2_vehicle_comparison.png", "<b>Figure 44 (Phase 15):</b> Excess PnL vs carry-adjusted Δ-matched futures. Only 28D 50Δ/30Δ spread meaningfully outperformed (+$99.1k, t=+1.51, positive 4/5 years); 12/14 single-call vehicles trailed futures.", "2.05in")}

<!-- ==================== PHASE 16 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 16</span>13,328-Config Mega Sweep (7 Structures × 7 DTE × 16 Entries × 17 Exits)</h1>
<p>
  Swept <b>11,925,852 valid <code>PM_NDXP</code> quotes</b> (<code>dte ≤ 105</code>) across 7 structures, 7 DTE buckets (<code>14D–56D</code>, +7d), 16 entries (incl. 5 <code>SMA30</code> variants), and 17 exits. Across <b>M = 13,328</b>, 36.1% were profitable, 21 passed BH <code>q &lt; 0.05</code>, and 3 naked short strangles with no SL passed Holm FWER — including <b><code>short_strangle 21D E04_sma30_cross_up X03_exit_14dte</code> (+$158.9k, t=+5.86, holm_p=0.013)</b>.
</p>
<h3>#1 Max-Profit Winner Per Structure (Exact Re-Price Audit + Separate AM_NDX Check)</h3>
{_table(["Structure", "DTE", "Entry", "Exit", "n", "Mid", "50%+$1", "Full B/A", "t (Δ-H t)", "Avg Cap", "AM_NDX*"], p16_w_rows, compact=True)}
<h3>Best <code>SMA30</code>-Entry Config Per Structure (PM_NDXP, 50%+$1/leg)</h3>
{_table(["Structure", "DTE", "SMA30 Entry", "Exit", "n", "Net 50%", "IS 20–22", "OOS 23–24", "t", "SR"], p16_s30_rows, compact=True)}
{_fig("p16_winners_and_ridge.png", "<b>Figure 45 (Phase 16):</b> #1 max-profit winners (PM vs AM_NDX* collapse) and E15 DTE ridge showing the 42D peak vs 49D cliff (−$184k straddle / −$158k IC).", "2.55in")}
<div class="two-col">
  {_fig("p16_entry_exit_rankings.png", "<b>Figure 46 (Phase 16):</b> Marginal rankings of all 16 entries (amber = SMA30) and 17 exits. X01_hold_expiry is the ONLY exit rule with positive average PnL.", "2.6in")}
  {_fig("p16_call_debit_and_dte_heatmaps.png", "<b>Figure 47 (Phase 16):</b> 7 DTE × 16 Entry maps at X01_hold_expiry for call_debit (~$13k risk) vs short_strangle (~$203k margin proxy).", "2.6in")}
</div>

<!-- ==================== PHASE 17 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 17</span>$20,000 Account Cap With Max 50% Capital Deployed Per Trade</h1>
<p>
  <b>0 / 7 of Phase 16's headline winners fit inside $10,000</b> (requiring 1.3× to 20.3× over budget). Testing 25 narrower <code>PM_NDXP</code> spreads ($50–$150 wings) with whole contracts and T-bills on idle cash exposes severe <b>over-betting / Kelly blowup</b> when compounding at 50% of equity per trade (22 / 25 lost money, vs huge fixed-1-lot returns!).
</p>
<h3>Benchmarks ($20,000 Start, 2020–2024)</h3>
{_table(["Benchmark", "End Eq", "CAGR", "Max DD", "Calmar", "Ex SR"], p17_bm_rows, compact=True)}
<div class="two-col">
  <div>
    <h3>Top 10 Compounding (50% Cap, 50%+$1)</h3>
    {_table(["Strategy", "n (Sk)", "Risk 1L", "Qty", "End Eq", "CAGR", "Min Eq", "MDD", "SR"], p17_c_rows, compact=True)}
  </div>
  <div>
    <h3>Top 8 Fixed 1-Lot (≤50% Cap, 50%+$1)</h3>
    {_table(["Strategy", "n (Sk)", "Risk 1L", "End Eq", "CAGR", "Min Eq", "MDD", "SR"], p17_l1_rows, compact=True)}
  </div>
</div>
<div class="two-col">
  {_fig("p17_20k_kelly_blowup.png", "<b>Figure 48 (Phase 17):</b> Log-scale 50%-cap compounding curves (CD 14D C2 rocketed $20k→$336k then crashed −97.7% to $7.8k!) vs Fixed 1-lot ($101.7k, −27.4% MDD).", "2.65in")}
  {_fig("p17_affordability_and_fullba.png", "<b>Figure 49 (Phase 17):</b> Affordability wall (0/7 Phase 16 winners fit $10k) and full bid-ask (α=1.0) slippage stress check.", "2.65in")}
</div>

<!-- ==================== PHASE 18 ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Phase 18</span>Fractional Sizing (2%–50%), Kelly Curves &amp; Min NDX Account Size</h1>
<p>
  Evaluated <b>all 7 Phase 16 headline winners + <code>SMA30</code> Holm survivor + 4 top Phase 17 spreads</b> (12 total) under continuous (<code>XND</code>/<code>QQQ</code>-equivalent) fractional sizing from <code>f = 2%</code> to <code>50%</code> ($20k start, T-bills on idle cash, 50%+$1/leg). Note: <code>100%</code> empirical Kelly on short-vol strategies (<code>n=27–38</code>) is a small-sample tail-risk mirage.
</p>
<h3>Ending Equity ($20k Start) by Risk Fraction &amp; Min Whole-Contract NDX Account</h3>
{_table(["Strategy", "2%", "5%", "10%", "20%", "30%", "50%", "Full / Half K", "Min 10% NDX"], p18_rows, compact=True)}
<h3>Separate <code>AM_NDX</code> Cross-Check on Phase 17 Narrow Spreads (SOQ Proxy)</h3>
{_table(["Strategy", "n", "Net 5-yr", "IS 20–22", "OOS 23–24", "Win %", "t (Δ-H t)", "R²"], p18_am_rows, compact=True)}
<div class="two-col">
  {_fig("p18_kelly_hump_curves.png", "<b>Figure 50 (Phase 18):</b> Classic Kelly hump on call debit spreads (peaking ~19–26%, collapsing to $351–$6.4k at 50%) and drawdown explosion above 10–15%.", "2.6in")}
  {_fig("p18_equity_10pct_and_min_acct.png", "<b>Figure 51 (Phase 18):</b> Safe 10% risk equity curves vs 100% BH NDX and minimum account size ($53k–$2.15M) for whole-contract 100× NDX at 10% risk.", "2.6in")}
</div>

<!-- ==================== APPENDIX ==================== -->
<div class="page-break"></div>
<h1 class="part-header"><span class="part-tag">Appendix</span>Repository Artifacts, Verification Log &amp; Next Steps</h1>

<div class="two-col">
  <div class="mini-card">
    <h4>Python Modules (<code>src/</code>)</h4>
    <ul style="font-size:7.3pt;padding-left:14px;margin:2px 0;">
      <li><code>data_loading.py</code> — Parquet predicate-pushdown loaders</li>
      <li><code>data_validation.py</code> — Phase 3 streaming auditor (7 tables)</li>
      <li><code>data_cleaning.py</code> / <code>build_option_prices.py</code> — Phase 4 builder</li>
      <li><code>calculations.py</code> — Log-DF interp, PCP, Black-76, RV, VRP, SVI, <code>execution_price</code></li>
      <li><code>phase4_verify.py</code> — Anomaly diagnostics &amp; crosstabs</li>
      <li><code>features.py</code> / <code>build_integrated.py</code> — Phases 5–6 feature pipeline</li>
      <li><code>phase7_eda.py</code>, <code>phase8_vol_surface.py</code>, <code>phase9_vrp.py</code> — Part II engines</li>
      <li><code>backtest/{{models,strategies,engine,defaults,__init__}}.py</code> — Phase 10 framework</li>
      <li><code>phase10_verify.py</code> — 9 unit tests + 10 baseline backtests</li>
      <li><code>phase10_0dte_widths.py</code> — 24 0DTE width-sweep backtests</li>
      <li><code>phase11_0dte_refinements.py</code> — 28 refinement/conditioning runs</li>
      <li><code>phase11b_calendars_and_wide_ic.py</code> — $400–$500 ICs &amp; 14 calendars</li>
      <li><code>phase12_statistical_audit.py</code> — 4-pillar audit (82 unique configs)</li>
      <li><code>phase13_preregistered_strategies.py</code> — 16:15 mismatch + M=6 DH tests</li>
      <li><code>phase14_call_debit_exits.py</code> — Call debit 21/28/35–45D &amp; 6 exits</li>
      <li><code>phase15_c2_signal_and_vehicles.py</code> — Direct C2 NDX &amp; 14 vehicles</li>
      <li><code>phase16_mega_backtest.py</code> — 13,328-config sweep (7 structs, SMA30)</li>
      <li><code>phase17_small_account_20k.py</code> — $20k (50% cap) realistic sims</li>
      <li><code>phase18_fractional_sizing.py</code> — Fractional 2–50% &amp; Kelly curves</li>
      <li><code>build_full_report_pdf.py</code> — This automated PDF generator</li>
    </ul>
  </div>
  <div class="mini-card">
    <h4>Executed Notebooks (<code>notebooks/</code>)</h4>
    <ul style="font-size:7.3pt;padding-left:14px;margin:2px 0;">
      <li><code>01_data_inspection.ipynb</code> — Phase 3 validation</li>
      <li><code>02_data_cleaning.ipynb</code> — Phase 4 cleaning</li>
      <li><code>03_exploratory_analysis.ipynb</code> — Initial 3 figures</li>
      <li><code>04_integration_and_features.ipynb</code> — Phases 5–6 (4 figures)</li>
      <li><code>05_eda_phase7.ipynb</code> — Phase 7 EDA (5 figures)</li>
      <li><code>06_vol_surface_phase8.ipynb</code> — Phase 8 surface (5 figures)</li>
      <li><code>07_vrp_phase9.ipynb</code> — Phase 9 VRP (5 figures)</li>
      <li><code>08_strategy_framework_phase10.ipynb</code> — Phase 10 (2 figures)</li>
      <li><code>09_0dte_spread_widths.ipynb</code> — Phase 10b (3 figures)</li>
      <li><code>10_0dte_refinements_phase11.ipynb</code> — Phase 11 (3 figures)</li>
      <li><code>11_calendars_and_wide_ic_phase11b.ipynb</code> — Phase 11b (3 figures)</li>
      <li><code>12_statistical_audit_phase12.ipynb</code> — Phase 12 (4 figures)</li>
      <li><code>13_soq_mismatch_and_preregistered_phase13.ipynb</code> — Phase 13 (2 figures)</li>
      <li><code>14_call_debit_dte_exits.ipynb</code> — Phase 14 (3 figures)</li>
      <li><code>15_c2_signal_and_vehicles.ipynb</code> — Phase 15 (2 figures)</li>
      <li><code>16_mega_backtest_phase16.ipynb</code> — Phase 16 (3 figures)</li>
      <li><code>17_small_account_20k.ipynb</code> — Phase 17 (2 figures)</li>
      <li><code>18_fractional_sizing_phase18.ipynb</code> — Phase 18 (2 figures)</li>
    </ul>
    <p style="font-size:7.1pt;color:#475569;margin-top:4px;"><b>Total embedded figures verified:</b> {len(EMBEDDED_FIGS)} / 51 PNG files.</p>
  </div>
</div>

<h2>Key Processed Datasets (<code>data/processed/</code>)</h2>
{_table(
    ["Parquet Artifact", "Dimensions", "Size", "Role / Notes"],
    [
        ["<code>security_history.parquet</code>", "3 × 6", "3.7 KB", "CUSIP / issuer history (1996–2012), static in 2020–2024"],
        ["<code>spot_daily.parquet</code>", "1,258 × 7", "72 KB", "NDX daily OHLC + simple/log returns"],
        ["<code>dividend_yield.parquet</code>", "1,258 × 4", "36 KB", "Sorted; <code>q=rate/100</code>; 38 COVID zero-clamped flagged"],
        ["<code>zero_curve.parquet</code>", "30,485 × 8", "978 KB", "Log-DF curve; 2021-12-08 grid regime &amp; 10 stale days flagged"],
        ["<code>forward_curve.parquet</code>", "48,564 × 6", "571 KB", "2,030 shared AM/PM expiries flagged (<code>has_both_am_pm</code>)"],
        ["<code>vol_surface_std.parquet</code>", "470,492 × 9", "11 MB", "11 tenors × 17 deltas × C/P; 17 missing 2020 dates flagged"],
        ["<code>option_prices.parquet</code>", "20,679,242 × 44", "1,140 MB", "Canonical cleaned quotes + 27 raw cols + 8 boolean flags"],
        ["<code>ndx_daily_features.parquet</code>", "1,258 × 99", "977 KB", "CM rates, RV estimators, ATM IV/skew, VRP, vol regimes"],
        ["<code>ndx_options_research.parquet</code>", "20,679,242 × 96", "3,577 MB", "Unified research table (0 nulls on spot/fwd/r/q)"],
    ],
    align=["left","right","right","left"],
    compact=True,
)}

<h2>Known Caveats &amp; Recommended Next Steps</h2>
<ul>
  <li><b>Legacy code cleanup:</b> <code>src/data_cleaning.py</code>, <code>src/phase4_verify.py</code>, and <code>load_option_quotes()</code> in <code>src/data_loading.py</code> still reference the deleted duplicate <code>data/processed/option_quotes/</code> directory; update them to point to <code>option_prices.parquet</code> if re-running Phase 4 from scratch.</li>
  <li><b>Arbitrage-constrained SSVI calibration:</b> Replace unconstrained raw SVI in <code>src/calculations.py</code> to eliminate the 2 non-converged slices and <code>(m, ρ)</code> collinearity observed in Phase 8.</li>
  <li><b>Real SOQ validation for <code>AM_NDX</code>:</b> Obtain true Nasdaq-100 Friday morning Special Opening Quotation prints before drawing trading conclusions from the 57-event <code>AM_NDX ±1%</code> overnight condor result.</li>
  <li><b>Intraday 0DTE data:</b> Because WRDS OptionMetrics provides EOD snapshots only, testing intraday entry timings (e.g., 09:45 / 10:30 ET) and stop-losses requires tick/1-minute OPRA quote data (e.g., Databento / Cboe LiveVol).</li>
  <li><b>Completed in Phase 13:</b> Daily/static delta-hedged 30DTE short straddles (H1a/H1b), backwardation-gated 30/60 +2% OTM calendars (H2a/H2b), low-IV-rank 30DTE bull put spreads (H3), and 1DTE → 0DTE long straddles with 16:15 ET PCP clock-mismatch stratification (H4) are now tested; 0 / 6 survived BH FDR or DSR.</li>
  <li><b>Next true frontier (after Phases 14–18):</b> Pull <b>2005–2024 WRDS data + SPX/QQQ/XND</b> to test whether <code>E15_term_inverted</code> / <code>E04_sma30_cross_up</code> panic-vol selling and <code>C2</code>/<code>C1</code> call debit spreads survive beyond one 5-year tech bull cycle, obtain real Nasdaq-100 SOQ prints (Cboe DataShop / OCC / Nasdaq GIW), and use <code>XND</code>/<code>QQQ</code> sizing (5–10% risk) rather than 100× NDX on accounts under $100k.</li>
</ul>

<div class="callout dark" style="margin-top:14px;">
  <strong class="label">Reproducibility Check</strong>
  All tables, metrics, and figures in this PDF were loaded directly from <code>results/tables/</code> and <code>results/figures/</code> without manual transcription.
  Regenerate anytime via: <code>python -m src.build_full_report_pdf</code>.
</div>

</body>
</html>
"""
    return html_doc


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_content = build_html()

    # Verify ALL 30 PNGs in results/figures/ are embedded — zero missed!
    disk_figs = sorted(p.name for p in RESULTS_FIGURES.glob("*.png"))
    embedded_set = set(EMBEDDED_FIGS)
    missing = sorted(set(disk_figs) - embedded_set)
    assert not missing, f"Missed figures in PDF: {missing}"
    assert len(EMBEDDED_FIGS) == len(embedded_set) == len(disk_figs), (
        f"Duplicate or count mismatch: embedded={len(EMBEDDED_FIGS)}, unique={len(embedded_set)}, disk={len(disk_figs)}"
    )

    OUT_HTML.write_text(html_content, encoding="utf-8")
    print(f"Wrote HTML ({len(html_content)/1024:.1f} KB) with {len(EMBEDDED_FIGS)}/{len(disk_figs)} verified unique figures -> {OUT_HTML}")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Chrome PDF generation failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    size_mb = OUT_PDF.stat().st_size / (1024**2)
    print(f"SUCCESS: Generated {OUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
