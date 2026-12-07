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

## 01 / 02 – rebuilding the database inputs (with the growth-factor fixes)

`01_initial_raw_upload_to_db.py` and `02_edit_and_upload_input_data_for_reg_regression.py` are
Erste's scripts (copied unchanged, except that 01 now reads the Excel files from `data/Data/`).
They compute the growth factors with `special_pctchg` / `special_cagr` from `util.py`, which
now contain our fixes:

- **CAGR exponent:** `1 / (step / 12)` instead of `1 / (-step / 12)` (every CAGR had the wrong sign).
- **Sign changes:** profit → loss now gives −100 (was +100) and loss → profit +100 (was −100);
  growth is measured against the absolute previous value, so for negative values a positive
  number still means "improved".

The database you got from Erste still contains the OLD values. To get the corrected ones:

1. Work on a copy, these scripts overwrite the database:
   `cp data/factormodel.sqlite data/factormodel_erste_original.sqlite` (keep the original safe).
2. Copy Erste's `code/Data/*.xlsx` into `data/Data/` (ignored by git).
3. From the `notebooks` folder:
   ```bash
   python clear_input_tables.py      # empties fm_input__raw and the edited tables (asks for confirmation)
   python 01_initial_raw_upload_to_db.py
   python 02_edit_and_upload_input_data_for_reg_regression.py
   ```
   Logs and charts go to `notebooks/output/` (ignored by git).
4. Re-run `05_clean_baseline.ipynb`. After the rebuild the CAGR factors have the right sign,
   so the `+1` signs in its GROWTH group are correct. With the OLD database they would need `-1`.

All team members should use the same rebuilt database so that results are comparable.
