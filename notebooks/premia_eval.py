"""
Shared helpers for the premia-forecasting work (notebook 05 onwards).

The factor model has two steps:
  1. Monthly cross-sectional regression  ->  one set of factor premia (betas) per month
  2. Forecast next month's premia        ->  expected return = forecast premia x exposures

Notebook 05 builds clean inputs for step 1 and two simple step-2 baselines.
Every new step-2 method (Kalman, regime models, macro timing, ...) only has to
produce a "forecast table" in the same shape and pass it to `evaluate()`, so all
methods are compared on identical data, dates and metrics.

Forecast table convention
-------------------------
  index   = month t (the month whose regression was the LAST one used)
  columns = 'intercept' + the feature columns of the panel
  row t   = premia forecast made at the end of month t for month t+1
            (may only use premia from months <= t)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------------
# Step 1: monthly cross-sectional regressions
# ---------------------------------------------------------------------------
def fit_monthly_premia(panel, feature_cols, y_col="y"):
    """
    Run one OLS regression per month: y_i(t) = a + sum_j b_j * x_ij(t) + e.

    Uses sklearn LinearRegression (same as notebook 03), NaN features -> 0
    (= cross-sectional mean of a z-scored factor) and drops zero-variance
    columns per month, exactly like notebook 03.

    Returns
    -------
    premia : DataFrame (index = date, columns = 'intercept' + feature_cols)
    diag   : DataFrame with per-month n, number of columns, matrix rank and
             condition number (rank < n_cols means the coefficients are not
             uniquely defined, e.g. a dummy trap).
    """
    premia, diag = {}, []
    for date, g in panel.groupby("date", sort=True):
        g = g[g[y_col].notna()]
        X = g[feature_cols].astype(float).fillna(0.0)
        keep = [c for c in feature_cols if X[c].std(ddof=0) > 1e-10]
        if len(g) < len(keep) + 10:
            continue
        Xk = X[keep].values
        model = LinearRegression().fit(Xk, g[y_col].values)
        row = pd.Series(np.nan, index=["intercept"] + list(feature_cols))
        row["intercept"] = model.intercept_
        row[keep] = model.coef_
        premia[date] = row

        Xc = np.column_stack([np.ones(len(Xk)), Xk])
        sv = np.linalg.svd(Xc, compute_uv=False)
        diag.append({
            "date": date,
            "n_companies": len(g),
            "n_columns_incl_intercept": Xc.shape[1],
            "matrix_rank": int((sv > sv[0] * max(Xc.shape) * np.finfo(float).eps).sum()),
            "condition_number": sv[0] / sv[-1] if sv[-1] > 0 else np.inf,
            "max_abs_coef": np.abs(model.coef_).max(),
        })
    premia = pd.DataFrame(premia).T.sort_index()
    premia.index.name = "date"
    return premia, pd.DataFrame(diag).set_index("date")


# ---------------------------------------------------------------------------
# Step 2: simple premia forecasts (baselines)
# ---------------------------------------------------------------------------
def forecast_rolling_mean(premia, window=12):
    """Erste's method: average of the last `window` monthly premia (incl. month t)."""
    return premia.rolling(window, min_periods=1).mean().where(
        premia["intercept"].rolling(window).count() >= window)


def forecast_expanding_mean(premia, min_periods=12):
    """Long-run average of all premia up to month t."""
    return premia.expanding(min_periods=1).mean().where(
        premia["intercept"].expanding().count() >= min_periods)


def forecast_last_month(premia):
    """Only last month's premia (what notebook 04 effectively does)."""
    return premia.copy()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def newey_west_tstat(x, lags):
    """t-stat of the mean of x with Newey-West (HAC) standard error."""
    x = pd.Series(x).dropna().values
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        s += 2 * w * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def predict(forecast_row, exposures, feature_cols):
    """Expected return per company = intercept + sum_j b_j * x_ij (missing b -> 0)."""
    b = forecast_row.reindex(feature_cols).fillna(0.0).values
    X = exposures[feature_cols].astype(float).fillna(0.0).values
    return pd.Series(forecast_row.get("intercept", 0.0) + X @ b, index=exposures.index)


def evaluate(forecast, panel, feature_cols, y_col="y", n_stocks=30,
             horizons=(1, 3), start=None, end=None):
    """
    Walk-forward evaluation of a premia forecast table.

    For every month t with a forecast:
      * exposures x(t+1) are combined with the forecast premia -> expected returns
        (x(t+1) is already lagged by the 2-month reporting lag from notebook 02,
         so it is known at the end of month t)
      * realized 1M return = y(t+1); realized 3M return = compounded y(t+1..t+3)
      * metrics: rank IC (Spearman) and top-N minus bottom-N equal-weighted return

    y is in percent (ret_1m_eur). For the 3M horizon the same expected-return
    ranking is used (constant premia forecast); methods that forecast a
    different premia path for months 2-3 can pass their own 3M forecast table
    and call evaluate(..., horizons=(3,)).

    Returns (monthly, summary) DataFrames.
    """
    panel = panel.set_index(["date", "fm_comp_id"]).sort_index()
    dates = sorted(panel.index.get_level_values(0).unique())
    pos = {d: i for i, d in enumerate(dates)}
    y = panel[y_col].unstack()  # date x company

    rows = []
    for t, frow in forecast.dropna(subset=["intercept"]).iterrows():
        if (start is not None and t < pd.Timestamp(start)) or (end is not None and t > pd.Timestamp(end)):
            continue
        i = pos.get(t)
        if i is None or i + 1 >= len(dates):
            continue
        t1 = dates[i + 1]
        exp_t1 = panel.loc[t1]
        pred = predict(frow, exp_t1, feature_cols)
        for h in horizons:
            if i + h >= len(dates):
                continue
            fut = dates[i + 1:i + 1 + h]
            # require consecutive months
            if (fut[-1].to_period("M") - t.to_period("M")).n != h:
                continue
            realized = ((1 + y.loc[fut] / 100).prod(min_count=h) - 1) * 100
            df = pd.DataFrame({"pred": pred, "real": realized.reindex(pred.index)}).dropna()
            if len(df) < 2 * n_stocks:
                continue
            ranked = df.sort_values("pred", ascending=False)
            top, bottom = ranked.head(n_stocks)["real"].mean(), ranked.tail(n_stocks)["real"].mean()
            rows.append({
                "date": t, "horizon_m": h, "n": len(df),
                "rank_ic": spearmanr(df["pred"], df["real"]).correlation,
                "top_return": top, "bottom_return": bottom,
                "universe_return": df["real"].mean(),
                "long_short": top - bottom,
                "top_minus_universe": top - df["real"].mean(),
            })
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame()

    summary = []
    for h, g in monthly.groupby("horizon_m"):
        lags = max(1, h)  # overlapping 3M windows -> more lags
        summary.append({
            "horizon_m": h,
            "months": len(g),
            "first": g["date"].min().date(), "last": g["date"].max().date(),
            "mean_rank_ic": g["rank_ic"].mean(),
            "ic_tstat_nw": newey_west_tstat(g["rank_ic"], lags),
            "pct_months_ic_pos": (g["rank_ic"] > 0).mean() * 100,
            "mean_long_short_pct": g["long_short"].mean(),
            "long_short_tstat_nw": newey_west_tstat(g["long_short"], lags),
            "annualized_long_short_pct": g["long_short"].mean() * 12 / h,
            "mean_top_minus_universe_pct": g["top_minus_universe"].mean(),
        })
    return monthly, pd.DataFrame(summary)
