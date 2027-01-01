# NDX Options Research Pipeline (2020–2024)

Code and unexecuted notebooks for an end-to-end empirical research pipeline on Nasdaq-100 (`NDX` AM-settled / `NDXP` PM-settled, `secid=102480`) options using **OptionMetrics IvyDB US** data from **WRDS** (`2020-01-02` to `2024-12-31`).

> **Data Availability & WRDS Licensing Notice:** This repository contains **code and cleared notebooks only**. No raw WRDS downloads, processed datasets, derived tables, figures, notebook cell outputs, or compiled reports are included, in order to comply with WRDS and OptionMetrics redistribution restrictions. To execute the notebooks or scripts, you must obtain your own licensed WRDS OptionMetrics access and place the source CSVs in `data/raw/`.

## Research Scope (Phases 1–18)

1. **Data Infrastructure & Audit (Phases 1–6):** Full-file validation, schema checks, quality-flag preservation, log-discount zero-curve interpolation, AM/PM-aware forward joins, realized-volatility estimators, and volatility regime construction.
2. **Empirical Market Structure (Phases 7–9):** Exploratory analysis of liquidity and bid-ask spreads across maturities and moneyness; implied volatility surface analysis (smiles, SVI fits, skew, term structure, PCA); and model-free vs. ATM volatility risk premium (VRP) measurement.
3. **Strategy Backtesting (Phases 10–11b):** Event-driven backtest engine (`src/backtest/`) modeling realistic bid/ask execution, commissions, collateral, and margin across 0DTE spread widths, delta/structure sweeps, wide iron condors, and long call calendars.
4. **Statistical & Microstructure Audits (Phases 12–13):** Multiple-testing corrections (Benjamini–Hochberg, Holm, Deflated Sharpe Ratio), out-of-sample stability and episode checks, NDX benchmark risk adjustment, AM SOQ settlement-proxy stress testing, 16:15 ET vs. 16:00 ET put-call parity basis diagnostics, and a preregistered hypothesis family (`M = 6`).
5. **Call Debit Spreads, Signal Verification & Mega Sweep (Phases 14–16):** Separate `AM_NDX` vs. `PM_NDXP` tests of `21 / 28 / 35–45 DTE` call debit spreads with zero-lookahead entries and adaptive exits (Phase 14); direct underlying `NDX` signal testing vs. `60Δ / 75Δ / 85Δ` long calls and `50Δ/30Δ` spreads (Phase 15); and a `13,328`-configuration sweep across `7` structures × `7` DTEs (`14–56`) × `16` entries × `17` exits (Phase 16).
6. **Small-Account Constraints & Fractional Sizing (Phases 17–18):** Whole-contract affordability and capital-cap backtesting (`$20,000` account, max `50%` deployed per trade; Phase 17), plus fractional sizing (`2%–50%`), empirical Kelly curves, and minimum whole-contract account size analysis (Phase 18).

## Repository Layout

```text
ndx-options-research/
├── data/                       # Empty placeholders; supply licensed WRDS CSVs locally
│   ├── raw/
│   ├── processed/
│   └── intermediate/
├── notebooks/                  # Phases 1–18 notebooks (outputs stripped automatically in Git)
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_integration_and_features.ipynb
│   ├── 05_eda_phase7.ipynb
│   ├── 06_vol_surface_phase8.ipynb
│   ├── 07_vrp_phase9.ipynb
│   ├── 08_strategy_framework_phase10.ipynb
│   ├── 09_0dte_spread_widths.ipynb
│   ├── 10_0dte_refinements_phase11.ipynb
│   ├── 11_calendars_and_wide_ic_phase11b.ipynb
│   ├── 12_statistical_audit_phase12.ipynb
│   ├── 13_soq_mismatch_and_preregistered_phase13.ipynb
│   ├── 14_call_debit_dte_exits.ipynb
│   ├── 15_c2_signal_and_vehicles.ipynb
│   ├── 16_mega_backtest_phase16.ipynb
│   ├── 17_small_account_20k.ipynb
│   └── 18_fractional_sizing_phase18.ipynb
├── scripts/
│   └── strip_notebook_outputs.py  # Git clean filter for notebook output stripping
├── src/                        # Pipeline, backtester, phase scripts, and PDF builder
│   ├── backtest/               # Engine, defaults, models, and strategy definitions
│   ├── data_loading.py
│   ├── data_validation.py
│   ├── data_cleaning.py
│   ├── build_option_prices.py
│   ├── build_integrated.py
│   ├── calculations.py
│   ├── features.py
│   ├── phase4_verify.py
│   ├── phase7_eda.py
│   ├── phase8_vol_surface.py
│   ├── phase9_vrp.py
│   ├── phase10_verify.py
│   ├── phase10_0dte_widths.py
│   ├── phase11_0dte_refinements.py
│   ├── phase11b_calendars_and_wide_ic.py
│   ├── phase12_statistical_audit.py
│   ├── phase13_preregistered_strategies.py
│   ├── phase14_call_debit_exits.py
│   ├── phase15_c2_signal_and_vehicles.py
│   ├── phase16_mega_backtest.py
│   ├── phase17_small_account_20k.py
│   ├── phase18_fractional_sizing.py
│   └── build_full_report_pdf.py
├── results/                    # Empty placeholders; populated locally when run
│   ├── figures/
│   ├── report/
│   └── tables/
├── LICENSE
├── README.md
└── requirements.txt
```

## Expected Input Files (Not Included)

Place or symlink your licensed OptionMetrics IvyDB US CSV exports into `data/raw/` using these filenames:

| Logical table | Expected filename | Primary key |
| --- | --- | --- |
| `security_history` | `Security_Name_History.csv` | `(secid, effect_date)` |
| `spot_daily` | `Security_Prices.csv` | `(date)` |
| `dividend_yield` | `Index_Dividend_Yield.csv` | `(date)` |
| `zero_curve` | `Zero_Coupon_Yield_curve.csv` | `(date, days)` |
| `forward_curve` | `Forward_Price.csv` | `(date, exdate, am_settlement)` |
| `vol_surface_std` | `Volatility_Surface.csv` | `(date, days, delta, cp_flag)` |
| `option_quotes` | `Options_Prices.csv` | `(date, optionid)` |

## Running the Pipeline (Requires WRDS Access)

1. Install dependencies (developed on Python 3.13):

```bash
pip install -r requirements.txt
```

2. Run the pipeline modules in order to generate local Parquet tables, summary outputs, figures, and the compiled report (all gitignored):

```bash
python -m src.data_validation
python -m src.data_cleaning
python -m src.build_option_prices
python -m src.build_integrated
python -m src.phase7_eda
python -m src.phase8_vol_surface
python -m src.phase9_vrp
python -m src.phase10_verify
python -m src.phase10_0dte_widths
python -m src.phase11_0dte_refinements
python -m src.phase11b_calendars_and_wide_ic
python -m src.phase12_statistical_audit
python -m src.phase13_preregistered_strategies
python -m src.phase14_call_debit_exits
python -m src.phase15_c2_signal_and_vehicles
python -m src.phase16_mega_backtest
python -m src.phase17_small_account_20k
python -m src.phase18_fractional_sizing
python -m src.build_full_report_pdf
```

3. Open notebooks interactively with:

```bash
jupyter lab
```

4. *(Optional, for contributors working locally with executed notebooks)* Enable the notebook output-stripping filter so outputs stay on disk locally without entering Git:

```bash
git config filter.strip-nb.clean "python3 scripts/strip_notebook_outputs.py"
git config filter.strip-nb.smudge cat
git config filter.strip-nb.required true
```

## Key Methodological & Data-Integrity Rules

1. **Keep raw WRDS downloads unchanged** (read-only in `data/raw/`).
2. **Preserve all observations — flag anomalies before filtering** (`is_zero_clamped`, `is_stale_repeat`, `is_crossed`, `has_valid_quote`, `is_null_iv`, `has_both_am_pm`).
3. **Keep AM- and PM-settled contracts separate** (`NDX` / `am_settlement=1` vs. `NDXP` / `am_settlement=0`).
4. **Preserve original `best_bid` and `best_offer` quotes.** Simulated trades buy at `best_offer` and sell at `best_bid` via `src.calculations.execution_price()`.
5. **Sort `Index_Dividend_Yield.csv` by `date`** before lags, diffs, or rolling calculations.
6. **Join `option_quotes` to `forward_curve` on `(date, exdate, am_settlement)`** to prevent many-to-many duplication on dates/expiries carrying both AM and PM rows.
7. **Interpolate `zero_curve` in log-discount space** (`log D = -r * T`) to preserve piecewise-constant forward rates across tenor-grid changes.
8. **Rescale units explicitly:** divide `zero_curve.rate` and `dividend_yield.rate` by `100`, and `strike_price` by `1,000`.
9. **Account for AM vs. PM settlement timing** in `t_years`, and flag `spot_open` as an SOQ proxy on `AM_NDX` expiries when historical SOQ/NOOP settlement prints are unavailable.

## License

[MIT](LICENSE)
