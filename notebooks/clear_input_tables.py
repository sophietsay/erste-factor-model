"""
Empty the factor-input tables of the database in config.json before re-running 01 and 02.

01 and 02 upload with an "insert or update" (upsert). Rows from an earlier run that the new
run no longer produces (e.g. a company that is now filtered out) would otherwise stay in the
tables. Run this on a COPY of Erste's database only.

Usage (from the notebooks folder):  python clear_input_tables.py
"""
import sqlite3

from util import load_db_config

TABLES = [
    "fm_input__raw",
    "fm_input__edited_for_reg_regression",
    "fm_attr__factors_overview_edited_for_reg_regression",
]

config = load_db_config("config.json")
answer = input(f"Delete all rows of {TABLES} in {config['db_path']}? Type 'yes': ")
if answer.strip().lower() != "yes":
    raise SystemExit("Cancelled, nothing deleted.")

con = sqlite3.connect(config["db_path"])
with con:
    for table in TABLES:
        n = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        con.execute(f'DELETE FROM "{table}"')
        print(f"{table}: deleted {n:,} rows")
con.execute("VACUUM")
con.close()
