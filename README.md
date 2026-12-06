# Erste Factor Model: CEE Equity Return Prediction

WU Industry Lab × Erste Group Research, December 2026.
Team project of four WU / QFin students. Final workshop and presentation: **Tue 15 Dec 2026**.

> **Confidential.** Erste asked that the materials (slides, readme, code, data) are not shared outside the team.
> Keep this repository **private** and never commit Erste's data, database or zip bundle.

## Goal

Using a factor model and the data provided by Erste, identify the stocks in the universe of the
largest listed CEE companies with the **highest expected returns over the next 1 and 3 months**,
and group the findings by **sector and country** with above-average expected returns.

The existing Erste notebooks (an R production pipeline ported to Python) are the **benchmark**.
We aim to improve on it using recent asset pricing and machine learning literature.

## Data (not in this repository)

- Source: FactSet workbooks, loaded into an SQLite database (`factormodel.sqlite`), snapshot ~July 2026.
- Universe: 539 companies, 403 after Erste's filters; 179 month-ends (2011-08 to 2026-06).
- Target: 1-month EUR price return; we also build a 3-month forward return.
- Features: 54 (value, growth, profitability, momentum, sentiment, size, leverage, liquidity,
  industry and country dummies).

See [`data/README.md`](data/README.md) for where to put the files locally.

## Repository structure

```
.
├── data/            # local only, ignored by git (Erste data, SQLite DB, parquet exports)
├── notebooks/       # exploratory and presentation notebooks
├── src/             # shared Python code (data loading, backtest harness, models, metrics)
├── results/
│   ├── figures/     # charts for the presentation
│   └── rankings/    # final 1M and 3M stock rankings
├── literature/      # notes on papers (no copyrighted PDFs)
├── presentation/    # slides and speaker notes
├── requirements.txt
└── README.md
```

## Plan

1. **Backtest harness:** strict walk-forward evaluation, 1M and 3M horizons (3M with embargo),
   rank IC with Newey-West t-stat, IC_IR, decile spreads, top-30 long-short Sharpe, drawdown, turnover.
2. **Baselines:** reproduce Erste's OLS (R replica) and Lasso α=0.1 (IC ≈ 0.035) inside the harness.
3. **Improvements:** pooled rolling-window Ridge / Lasso / Elastic Net with walk-forward tuning,
   rank-transformed target, feature cleanup, LightGBM, simple ensemble.
4. **Output:** live 1M and 3M rankings, aggregated by country / region and sector.

## Getting started

```bash
git clone <repo-url>
cd erste-factor-model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Working together

- Pull before you start: `git pull`.
- Work on a branch per task (`git checkout -b feature/lightgbm`), then open a pull request into `main`.
- Clear notebook outputs before committing large notebooks.
- Never commit data, credentials or the Erste zip.

## Team

| Name | Focus |
|------|-------|
|      |       |
|      |       |
|      |       |
|      |       |

## Key references

- Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*, RFS
- Hanauer & Kalsbach (2023), *Machine learning and the cross-section of emerging market stock returns*, EMR
- Kelly, Pruitt & Su (2019), *Characteristics are Covariances*, JFE
- Avramov, Cheng & Metzker (2023), *Machine Learning vs. Economic Restrictions*, Management Science
