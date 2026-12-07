# Notebooks

Name notebooks with a number and topic, e.g. `01_data_export.ipynb`, `02_baselines.ipynb`.

## 05_clean_baseline.ipynb

Fixes the regression inputs of Erste's notebooks 03/04 (industry dummy trap, broken Austria
baseline, duplicate local/EUR return factors, tiny-country dummies → regions), rebuilds the
monthly factor premia and evaluates three simple premia forecasts (Erste's 12-month average,
expanding mean, last month) with a walk-forward backtest (rank IC, top-30 minus bottom-30, 1M and 3M).

Files it needs (all in this folder):
- `premia_eval.py` – shared helpers: monthly regressions, baseline forecasts, `evaluate()`
- `util.py` – Erste's utility module (only `load_db_config` is used)
- `config.json` – path to the database, relative to this folder: `../data/factormodel.sqlite`

How to run:
1. Copy Erste's `db/factormodel.sqlite` into `data/` (ignored by git, never commit it).
2. `pip install -r requirements.txt`
3. Start Jupyter from this folder (`cd notebooks && jupyter lab`) and run all cells.

The database is opened read-only. Outputs are written to `notebooks/Data/OUTPUT/clean_baseline/`
(ignored by git).
