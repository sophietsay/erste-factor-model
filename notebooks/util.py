"""
Shared utility functions for the FactorModel2026 code_2026 scripts/notebooks.
"""

import json
import logging
import os
import sqlite3
from datetime import date, datetime

import numpy as np
from sqlalchemy import MetaData, Table, create_engine
from sqlalchemy.dialects.sqlite import insert


try:
    from scipy.stats import false_discovery_control
except ImportError:
    from statsmodels.stats.multitest import multipletests

    def false_discovery_control(ps, *, axis=0, method="bh"):
        if method != "bh":
            raise ValueError("Only the Benjamini-Hochberg method is supported")
        values = np.asarray(ps)
        adjusted = np.apply_along_axis(
            lambda row: multipletests(row, method="fdr_bh")[1],
            axis,
            values,
        )
        return adjusted


# Return DATE / DATETIME columns as Python date / datetime (as the former MariaDB driver did)
sqlite3.register_converter("DATE", lambda b: date.fromisoformat(b.decode()))
sqlite3.register_converter("DATETIME", lambda b: datetime.fromisoformat(b.decode()))


def special_pctchg(df, step=12):
    """
    Calculate percentage change for dataframe columns with special sign-change logic.

    If consecutive values have a sign change:
    - First positive, second negative -> 1
    - First negative, second positive -> -1
    - First negative, second negative -> min(pct_chg, 1)

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe

    Returns
    -------
    pd.DataFrame
        Percentage change with special sign-change handling
    """
    # Calculate percentage change vertically (row-wise for columns)
    pct_chg = df.pct_change(periods=step, fill_method=None)

    # Get current and previous values to compare signs
    current = df
    previous = df.shift(step)

    # Identify sign changes
    # Positive to negative: previous > 0 and current < 0
    pos_to_neg = (previous > 0) & (current < 0)

    # Negative to positive: previous < 0 and current > 0
    neg_to_pos = (previous < 0) & (current > 0)

    # Negative to negative: previous < 0 and current < 0
    neg_to_neg = (previous < 0) & (current < 0)

    # Very small values close to zero can cause issues, so we can set a threshold
    threshold = 1e-10
    x_to_small = (np.abs(current) < threshold)
    small_to_x = (np.abs(previous) < threshold)

    # Apply special logic
    pct_chg[pos_to_neg] = 1  # Assign 1 for pos to neg
    pct_chg[neg_to_pos] = -1  # Assign -1 for neg to pos
    pct_chg[neg_to_neg] = np.minimum(pct_chg[neg_to_neg], 1)  # Assign max 1 for neg to neg
    pct_chg[x_to_small] = 0  # Assign 0 for very small values in numerator
    pct_chg[small_to_x] = np.abs(pct_chg[small_to_x])  # ensure that the sign is positive for very small values in denominator

    return pct_chg * 100


def special_cagr(df, step=60):
    """
    Calculate cagr for dataframe columns with special sign-change logic.

    If consecutive values have a sign change:
    - First positive, second negative -> 1
    - First negative, second positive -> -1
    - First negative, second negative -> min(cagr, 1)

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe

    Returns
    -------
    pd.DataFrame
        CAGR with special sign-change handling
    """
    # Calculate percentage change vertically (row-wise for columns)
    cagr = (df / df.shift(step)) ** (1 / (-step / 12)) - 1

    # Get current and previous values to compare signs
    current = df
    previous = df.shift(step)

    # Identify sign changes
    # Positive to negative: previous > 0 and current < 0
    pos_to_neg = (previous > 0) & (current < 0)

    # Negative to positive: previous < 0 and current > 0
    neg_to_pos = (previous < 0) & (current > 0)

    # Negative to negative: previous < 0 and current < 0
    neg_to_neg = (previous < 0) & (current < 0)

    # Very small values close to zero can cause issues, so we can set a threshold
    threshold = 1e-10
    x_to_small = (np.abs(current) < threshold)
    small_to_x = (np.abs(previous) < threshold)

    # Apply special logic
    cagr[pos_to_neg] = 1  # Assign 1 for pos to neg
    cagr[neg_to_pos] = -1  # Assign -1 for neg to pos
    cagr[neg_to_neg] = np.minimum(cagr[neg_to_neg], 1)  # Assign max 1 for neg to neg
    cagr[x_to_small] = 0  # Assign 0 for very small values in numerator
    cagr[small_to_x] = np.abs(cagr[small_to_x])  # ensure that the sign is positive for very small values in denominator

    return cagr * 100


_reflected = {}


def insert_on_duplicate(table, conn, keys, data_iter):
    """
    Custom pandas.DataFrame.to_sql "method" that handles duplicate key conflicts.
    Uses SQLite's ON CONFLICT DO UPDATE to update existing records with the
    newest values. Tables without a primary key are simply appended to.
    """
    rows = [dict(zip(keys, row)) for row in data_iter]
    if not rows:
        return
    # Reflect the real column types so dates are stored as in the database
    target = _reflected.get(table.name)
    if target is None:
        target = _reflected[table.name] = Table(table.name, MetaData(), autoload_with=conn)
    pk = [c.name for c in target.primary_key.columns]
    stmt = insert(target)
    if pk:
        stmt = stmt.on_conflict_do_update(
            index_elements=pk,
            set_={k: stmt.excluded[k] for k in keys if k not in pk},
        )
    conn.execute(stmt, rows)


def load_db_config(config_path="config.json"):
    """Load DB settings from a JSON file; db_path is resolved relative to that file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["db_path"] = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(config_path)), config["db_path"]))
    config["db_name"] = os.path.basename(config["db_path"])
    return config


def get_db_engine(config):
    """Build a SQLAlchemy engine for the local SQLite database from load_db_config()."""
    return create_engine(f"sqlite:///{config['db_path']}", echo=False,
                         connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})


def setup_logger(name, log_file, level=logging.INFO):
    """Configure and return a logger that writes to both a log file and the console."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def save_current_fig(output_dir, filename):
    """Save the current matplotlib figure to output_dir/filename and close it."""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight")
    plt.close()
