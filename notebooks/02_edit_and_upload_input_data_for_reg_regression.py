"""
Standalone script version of 02_edit_and_upload_input_data_for_reg_regression.ipynb.

Downloads the raw factor panel + attribute tables from the database, adds
country/industry (and other categorical) dummy indicators, cleans/filters
companies and factors, shifts dates by the reporting lag and derives the
dependent variable, caps price ratios, winsorizes, standardizes per date,
runs a Missing-Completely-At-Random (MCAR) diagnostic, fills remaining NaNs,
and uploads the edited factor panel plus the matching factors_overview rows
to the database.

Charts and the run log are written to ./output/02/.
"""

import itertools
import os
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from util import (
    insert_on_duplicate,
    load_db_config,
    get_db_engine,
    setup_logger,
    save_current_fig,
)

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "02")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")

# -------------------------------------------------------------------
# Notebook parameters
# -------------------------------------------------------------------
LOG_TRANSFORM = False          # log-transform the dependent variable (y) before regression
R_MODEL_FACTORS_ONLY = False   # use only original factors of the R model
CAP_PRICE_RATIOS = True        # cap price ratios as in the original model (avoid extreme outliers)
PRICE_RATIOS = ['P/E', 'P/B', 'P/REVENUE', 'P/CF', 'P/FCF']
WINSORIZATION_PERCENTILE = 0.01
REPORTING_LAG = 2              # months to shift factors by
RET_CUR = "eur"                # currency of the dependent variable


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger("nb02", os.path.join(OUTPUT_DIR, "02.log"))

    # -------------------------------------------------------------------
    # Data download
    # -------------------------------------------------------------------
    config = load_db_config(CONFIG_PATH)
    db_conn = get_db_engine(config)
    logger.info(f"Database connection established to: {config['db_name']}")

    companies = pd.read_sql("SELECT * FROM fm_attr__companies", db_conn)
    companies['fm_comp_id'] = companies['fm_comp_id'].astype(int)
    logger.info(f"Companies table downloaded: {companies.shape[0]} rows, {companies.shape[1]} columns")
    logger.debug(f"companies preview:\n{companies.head()}")

    factors_overview = pd.read_sql("SELECT * FROM fm_attr__factors_overview", db_conn)
    factors_overview['factor_id'] = factors_overview['factor_id'].astype(int)
    factors_overview = factors_overview.drop(columns='update_timestamp')
    logger.info(f"Factors_overview table downloaded: {factors_overview.shape[0]} rows, {factors_overview.shape[1]} columns")
    logger.debug(f"factors_overview preview:\n{factors_overview.head()}")

    input__raw = pd.read_sql("SELECT * FROM fm_input__raw", db_conn)
    input__raw['date'] = pd.to_datetime(input__raw['date'])
    input__raw['fm_comp_id'] = input__raw['fm_comp_id'].astype(int)
    input__raw['factor_id'] = input__raw['factor_id'].astype(int)
    if R_MODEL_FACTORS_ONLY:
        r_model_factors = factors_overview[factors_overview['is_original'] == 1]['factor_id'].unique().tolist()
        input__raw = input__raw[input__raw['factor_id'].isin(r_model_factors)]
    else:
        is_active_id = factors_overview[factors_overview['is_active'] == 1]['factor_id'].unique().tolist()
        input__raw = input__raw[input__raw['factor_id'].isin(is_active_id)]
    input__raw['is_extreme'] = input__raw['is_extreme'].astype(bool)

    # Ensure that the 'value' column is numeric, or otherwise turn into indicator dummies
    str_factors = factors_overview[
        (factors_overview["unit"] == "categorical") & (factors_overview["is_active"] == 1)
    ]['factor_id'].unique().tolist()

    if len(str_factors) == 0:
        input__raw['value'] = pd.to_numeric(input__raw['value'], errors='coerce')
    else:
        input__raw.loc[~input__raw['factor_id'].isin(str_factors), 'value'] = pd.to_numeric(
            input__raw.loc[~input__raw['factor_id'].isin(str_factors), 'value'], errors='coerce'
        )

        logger.info("Adding dummy indicator variables for string factors...")
        for factor_id in str_factors:
            logger.debug(
                f"... Processing factor_id: {factor_id} - "
                f"{factors_overview[factors_overview['factor_id'] == factor_id]['indicator'].values[0]}"
            )
            unique_values = input__raw[input__raw['factor_id'] == factor_id]['value'].dropna().unique()

            max_factor_id = factors_overview['factor_id'].max()
            new_factor_rows = []
            for idx, value in enumerate(unique_values):
                new_factor_id = max_factor_id + idx + 1
                factor_meta = factors_overview.loc[factors_overview['factor_id'] == factor_id].iloc[0]

                new_factor_rows.append({
                    'factor_id': new_factor_id,
                    'factor_group': factor_meta['factor_group'],
                    'indicator': factor_meta['indicator'],
                    'type': 'indicator',
                    'reporting_period': factor_meta['reporting_period'],
                    'fx': factor_meta['fx'],
                    'downloading_frq': factor_meta['downloading_frq'],
                    'unit': 'binary',
                    'sheet_name': f"indicator_{factor_meta['sheet_name']}_{value}",
                    'calc_status': factor_meta['calc_status'],
                    'div_neg_status': factor_meta['div_neg_status'],
                    'is_active': factor_meta['is_active'],
                    'is_original': factor_meta['is_original'],
                })

                input__raw.loc[
                    (input__raw['factor_id'] == factor_id) & (input__raw['value'] == value), 'factor_id'
                ] = new_factor_id

            new_factors_df = pd.DataFrame(new_factor_rows)
            factors_overview = pd.concat([factors_overview, new_factors_df], ignore_index=True)
            logger.debug(f"... Added {len(new_factor_rows)} dummy indicators to factors_overview for factor_id {factor_id}.")

            str_factor_data = []
            for idx, value in enumerate(unique_values):
                new_factor_id = max_factor_id + idx + 1
                df_new = pd.DataFrame(columns=["date", "factor_id", "fm_comp_id", "value", "is_extreme"])
                df_new[["date", "fm_comp_id", "is_extreme"]] = input__raw.loc[
                    input__raw['factor_id'] == factor_id, ["date", "fm_comp_id", "is_extreme"]
                ]
                df_new["factor_id"] = new_factor_id
                df_new["value"] = input__raw.loc[input__raw['factor_id'] == factor_id, "value"]
                str_factor_data.append(df_new)

            logger.debug(f"... Created {len(str_factor_data):,} dummy indicator observations")

            str_factor_df = pd.concat(str_factor_data, ignore_index=True)
            input__raw = pd.concat([input__raw, str_factor_df], ignore_index=True)
            input__raw = input__raw[input__raw['factor_id'] != factor_id]

        logger.info(f"Total rows in input__raw after adding dummy indicators: {len(input__raw):,}")
        logger.info(f"Total unique factors: {input__raw['factor_id'].nunique()}")

    logger.info(f"Input__raw table downloaded: {input__raw.shape[0]} rows, {input__raw.shape[1]} columns")
    logger.debug(f"input__raw preview:\n{input__raw.head()}")

    factor_values = input__raw.drop(columns=['update_timestamp']).copy()

    # -------------------------------------------------------------------
    # Adding industry dummy
    # -------------------------------------------------------------------
    logger.info("Adding industry indicator variables...")

    unique_industries = companies['factset_gen_ind_id'].dropna().unique()
    logger.info(f"Found {len(unique_industries)} unique industries: {sorted(unique_industries)}")

    max_factor_id = factors_overview['factor_id'].max()
    industry_factor_mapping = {}

    new_factor_rows = []
    for idx, industry_id in enumerate(sorted(unique_industries)):
        new_factor_id = max_factor_id + idx + 1
        industry_factor_mapping[industry_id] = new_factor_id

        new_factor_rows.append({
            'factor_id': new_factor_id,
            'factor_group': 'INDUSTRY',
            'indicator': f'INDUSTRY INDICATOR {int(industry_id)}',
            'type': 'indicator',
            'reporting_period': 'Not Applied',
            'fx': 'Not Applied',
            'downloading_frq': 'Not Applied',
            'unit': 'binary',
            'sheet_name': f'industry_{int(industry_id)}',
            'calc_status': 'DONE',
            'div_neg_status': 'FALSE',
            'is_active': 1,
            'is_original': 0,
        })

    new_factors_df = pd.DataFrame(new_factor_rows)
    factors_overview = pd.concat([factors_overview, new_factors_df], ignore_index=True)
    logger.info(f"Added {len(new_factor_rows)} industry indicators to factors_overview")

    industry_data = []
    industry_mapping = companies.set_index('fm_comp_id')['factset_gen_ind_id'].to_dict()

    for comp_id in factor_values['fm_comp_id'].unique():
        comp_industry = industry_mapping.get(comp_id)

        if pd.notna(comp_industry) and comp_industry in industry_factor_mapping:
            comp_dates = factor_values[factor_values['fm_comp_id'] == comp_id]['date'].unique()
            for date in comp_dates:
                for industry_id, factor_id in industry_factor_mapping.items():
                    value = 1.0 if industry_id == comp_industry else 0.0
                    industry_data.append({
                        'fm_comp_id': comp_id,
                        'date': date,
                        'factor_id': factor_id,
                        'value': value,
                        'is_extreme': False,
                    })

    logger.info(f"Created {len(industry_data):,} industry indicator observations")

    industry_df = pd.DataFrame(industry_data)
    factor_values = pd.concat([factor_values, industry_df], ignore_index=True)

    logger.info(f"Total rows in factor_values after adding industry indicators: {len(factor_values):,}")
    logger.info(f"Total unique factors: {factor_values['factor_id'].nunique()}")
    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    nan_date_rows = factor_values[factor_values['date'].isna()]
    if not nan_date_rows.empty:
        logger.warning(f"Rows with NaN date:\n{nan_date_rows}")

    # -------------------------------------------------------------------
    # Adding country dummies
    # -------------------------------------------------------------------
    # Following R methodology: Austria (AT) will be excluded as baseline
    logger.info("Adding country indicator variables...")

    unique_countries = companies['aggr_country_iso2'].dropna().unique()
    logger.info(f"Found {len(unique_countries)} unique countries: {sorted(unique_countries)}")

    baseline_country = 'AT'
    countries_to_include = [c for c in unique_countries if c != baseline_country]
    logger.info(f"Creating dummies for {len(countries_to_include)} countries (excluding {baseline_country} as baseline)")

    max_factor_id = factors_overview['factor_id'].max()
    country_factor_mapping = {}

    new_factor_rows = []
    country_factor_id = []
    for idx, country_code in enumerate(sorted(countries_to_include)):
        new_factor_id = max_factor_id + idx + 1
        country_factor_id.append(new_factor_id)
        country_factor_mapping[country_code] = new_factor_id

        new_factor_rows.append({
            'factor_id': new_factor_id,
            'factor_group': 'COUNTRY',
            'indicator': f'COUNTRY INDICATOR {country_code}',
            'type': 'indicator',
            'reporting_period': 'Not Applied',
            'fx': 'Not Applied',
            'downloading_frq': 'Not Applied',
            'unit': 'binary',
            'sheet_name': f'country_{country_code}',
            'calc_status': 'DONE',
            'div_neg_status': 'FALSE',
            'is_active': 1,
            'is_original': 1,
        })

    new_factors_df = pd.DataFrame(new_factor_rows)
    factors_overview = pd.concat([factors_overview, new_factors_df], ignore_index=True)
    logger.info(f"Added {len(new_factor_rows)} country indicators to factors_overview")

    country_data = []
    country_mapping = companies.set_index('fm_comp_id')['aggr_country_iso2'].to_dict()

    for comp_id in factor_values['fm_comp_id'].unique():
        comp_country = country_mapping.get(comp_id)

        if pd.notna(comp_country) and comp_country in country_factor_mapping:
            comp_dates = factor_values[factor_values['fm_comp_id'] == comp_id]['date'].unique()
            for date in comp_dates:
                for country_code, factor_id in country_factor_mapping.items():
                    value = 1.0 if country_code == comp_country else 0.0
                    country_data.append({
                        'fm_comp_id': comp_id,
                        'date': date,
                        'factor_id': factor_id,
                        'value': value,
                        'is_extreme': False,
                    })

    logger.info(f"Created {len(country_data):,} country indicator observations")

    country_df = pd.DataFrame(country_data)
    factor_values = pd.concat([factor_values, country_df], ignore_index=True)

    logger.info(f"Total rows in factor_values after adding country indicators: {len(factor_values):,}")
    logger.info(f"Total unique factors: {factor_values['factor_id'].nunique()}")
    logger.info(f"Baseline country ({baseline_country}) excluded from dummies")
    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    nan_date_rows = factor_values[factor_values['date'].isna()]
    if not nan_date_rows.empty:
        logger.warning(f"Rows with NaN date:\n{nan_date_rows}")

    # -------------------------------------------------------------------
    # Data edit: drop companies and factors
    # -------------------------------------------------------------------
    factors_exclude = factors_overview[
        factors_overview['factor_group'].isin(['COUNTRY', 'INDUSTRY'])
    ]['factor_id'].unique().tolist()

    # 1. Drop companies that have no momentum factor (ret_1m_eur) assigned
    return_id = factors_overview.loc[factors_overview['factor_group'] == 'MOMENTUM', 'factor_id'].values
    comp_keep = factor_values[(factor_values['factor_id'].isin(return_id))].groupby(
        'fm_comp_id'
    ).agg({'value': lambda x: x.isna().any()}).reset_index()
    comp_keep = comp_keep.loc[comp_keep['value'] == False, 'fm_comp_id'].unique()
    logger.info(f"Number of companies before dropping: {len(companies)}")
    logger.info(f"After step 1 (momentum factor assigned, no NaN): {len(comp_keep)} companies remain")

    # 2. Drop companies that have no assigned factset general industry classification
    comp_keep = [comp for comp in comp_keep if comp in companies[companies['factset_gen_ind_id'].notnull()].fm_comp_id.unique()]
    logger.info(f"After step 2 (factset industry classification assigned): {len(comp_keep)} companies remain")

    # 3. Drop companies that have occurrence more than 50% of time in a factor -99999999
    neg_denom_id = factors_overview[factors_overview['div_neg_status'] == 'TRUE']['factor_id']
    factor_values_neg_denom = factor_values[factor_values['factor_id'].isin(neg_denom_id)].groupby(
        ['factor_id', 'fm_comp_id']
    ).agg({'value': lambda x: (x == -99999999).sum() / x.notnull().sum()}).reset_index()
    comp_keep = [comp for comp in comp_keep if comp not in factor_values_neg_denom[factor_values_neg_denom['value'] > 0.5].fm_comp_id.unique()]
    logger.info(f"After step 3 (<=50% occurrence of -99999999 in neg-denom factors): {len(comp_keep)} companies remain")

    # 4. Drop companies that have -99999999 for more than 3*12 consecutive dates in a factor
    # (kept disabled, matching the notebook - see original comment there)
    # consec_problematic = 4*12
    # factor_values_neg_denom = factor_values[factor_values['factor_id'].isin(neg_denom_id)].sort_values('date').groupby(['factor_id', 'fm_comp_id']).agg({'value': lambda x: (x == -99999999).astype(int).groupby((x != -99999999).cumsum()).cumsum().max()}).reset_index()
    # comp_keep = [comp for comp in comp_keep if comp not in factor_values_neg_denom[factor_values_neg_denom['value'] > consec_problematic].fm_comp_id.unique()]

    # 5. Drop companies that have no analyst coverage for any of the remaining companies
    est_factors = factors_overview[factors_overview['type'] == "EST"].factor_id
    comp_with_some_est = factor_values[factor_values['factor_id'].isin(est_factors)].fm_comp_id.unique()
    comp_keep = [comp for comp in comp_keep if comp in comp_with_some_est]
    logger.info(f"After step 5 (has some analyst/EST coverage): {len(comp_keep)} companies remain")

    # 6. Drop companies that have any NA in the companies table
    comp_keep = [comp for comp in comp_keep if comp in companies.dropna().fm_comp_id.unique()]
    logger.info(f"After step 6 (no NA in companies table): {len(comp_keep)} companies remain")

    logger.info(f"Number of companies after dropping: {len(comp_keep)}")

    # Now drop all companies that are not in comp_keep
    factor_values = factor_values[factor_values['fm_comp_id'].isin(comp_keep)]

    # 7. Drop factors that have no values for any of the remaining companies
    logger.info(f"Number of factors before dropping those with no values: {factor_values['factor_id'].nunique()}")
    factor_keep = factor_values.groupby('factor_id').agg({'value': lambda x: x.notnull().sum()}).reset_index()
    factor_keep = factor_keep.loc[factor_keep['value'] > 0, 'factor_id'].unique()
    factor_values = factor_values[factor_values['factor_id'].isin(factor_keep)]
    logger.info(f"Number of factors after dropping those with no values: {factor_values['factor_id'].nunique()}")

    # Create a complete grid of all companies, dates, and factors
    logger.info(f"Before creating complete grid: {len(factor_values)}")

    all_companies = factor_values['fm_comp_id'].unique()
    all_dates = factor_values['date'].unique()
    all_factors = factor_values['factor_id'].unique()

    complete_grid = pd.DataFrame(
        list(itertools.product(all_companies, all_dates, all_factors)),
        columns=['fm_comp_id', 'date', 'factor_id']
    )

    factor_values = complete_grid.merge(
        factor_values[['fm_comp_id', 'date', 'factor_id', 'value', 'is_extreme']],
        on=['fm_comp_id', 'date', 'factor_id'],
        how='left'
    )

    logger.info(f"After creating complete grid: {len(factor_values)}")

    # Drop date and company combinations where date is lower than date of first return_id observation for the company
    date_first_return = factor_values[
        (factor_values['factor_id'].isin(return_id)) & (factor_values['value'].notna())
    ].groupby('fm_comp_id').agg({'date': 'min'}).reset_index()
    factor_values = factor_values.merge(date_first_return, on='fm_comp_id', how='left', suffixes=('', '_first_return'))
    factor_values = factor_values[factor_values['date'] >= factor_values['date_first_return']]
    factor_values = factor_values.drop(columns=['date_first_return'])

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Handle NaN
    # -------------------------------------------------------------------
    logger.info(f"Number of NaN before dropping extreme and filling in factors_values: {factor_values['value'].isna().sum()}")

    # Turn all -99999999 values into NaN for the remaining companies and factors
    factor_values.loc[(factor_values['value'] == -99999999), 'value'] = np.nan

    # Turn all is_extreme == TRUE into NaN for the remaining companies and factors
    factor_values.loc[factor_values['is_extreme'] == True, 'value'] = np.nan
    factor_values = factor_values.drop(columns=['is_extreme'])

    logger.info(f"Number of NaN after dropping extreme and before filling in factors_values: {factor_values['value'].isna().sum()}")

    # Now forward fill the NaN values for the remaining companies and factors depending on the value
    # of 'reporting_period' for up to 12 consecutive months, but exclude momentum factor (ret_1m_eur)
    # from forward filling. For annual factors, forward fill for up to 12 months, and for non-annual
    # factors, forward fill for up to 3 months.
    annual_factors = factors_overview[factors_overview['reporting_period'] == 'ANNUAL'].factor_id

    factor_values = factor_values.sort_values(['fm_comp_id', 'factor_id', 'date'])

    factor_values.loc[
        ~(factor_values['factor_id'].isin(return_id)) & (factor_values['factor_id'].isin(annual_factors)),
        'value'
    ] = factor_values.groupby(['fm_comp_id', 'factor_id'])['value'].ffill(limit=12)

    factor_values.loc[
        ~(factor_values['factor_id'].isin(return_id)) & (~factor_values['factor_id'].isin(annual_factors)),
        'value'
    ] = factor_values.groupby(['fm_comp_id', 'factor_id'])['value'].ffill(limit=3)

    logger.info(f"After forward filling number of rows: {len(factor_values)}")
    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")
    logger.info(f"Number of NaN after dropping extreme and filling in factors_values: {factor_values['value'].isna().sum()}")

    # -------------------------------------------------------------------
    # Shifting data by reporting lag and creating the dependent variable
    # -------------------------------------------------------------------
    if RET_CUR == "local":
        return_factor_name = 'ret_1m_local'
    elif RET_CUR == "eur":
        return_factor_name = 'ret_1m_eur'
    else:
        return_factor_name = f'ret_{RET_CUR}_1m'

    return_factor_id = factors_overview.loc[
        factors_overview['sheet_name'] == return_factor_name, 'factor_id'
    ].values

    if len(return_factor_id) > 0:
        return_factor_id = return_factor_id[0]
        logger.info(f"Return factor '{return_factor_name}' (ID: {return_factor_id}) found")
    else:
        return_factor_id = None
        logger.warning(f"Return factor '{return_factor_name}' not found in factors_overview")

    # Create dependent_var as a copy of the return factor. factor_id 0 is reserved
    # for the dependent variable (never used by any real factor) instead of adding
    # a new row/factor_id to factors_overview via the usual max_factor_id+1 scheme.
    dependent_var = None
    if return_factor_id is not None:
        dependent_var_data = factor_values[factor_values['factor_id'] == return_factor_id].copy()

        dependent_var = 0
        dependent_var_data['factor_id'] = dependent_var

        factors_overview = pd.concat([
            factors_overview,
            pd.DataFrame({
                'factor_id': [dependent_var],
                'factor_group': ['dependent_var'],
                'indicator': ['Dependent Variable (Return)'],
                'type': ['DEP'],
                'reporting_period': [factors_overview[factors_overview['factor_id'] == return_factor_id]['reporting_period'].values[0]],
                'fx': [factors_overview[factors_overview['factor_id'] == return_factor_id]['fx'].values[0]],
                'downloading_frq': [factors_overview[factors_overview['factor_id'] == return_factor_id]['downloading_frq'].values[0]],
                'unit': [factors_overview[factors_overview['factor_id'] == return_factor_id]['unit'].values[0]],
                'sheet_name': 'dep_var',
                'calc_status': [factors_overview[factors_overview['factor_id'] == return_factor_id]['calc_status'].values[0]],
                'div_neg_status': [factors_overview[factors_overview['factor_id'] == return_factor_id]['div_neg_status'].values[0]],
                'is_active': [factors_overview[factors_overview['factor_id'] == return_factor_id]['is_active'].values[0]],
                'is_original': [factors_overview[factors_overview['factor_id'] == return_factor_id]['is_original'].values[0]],
            })
        ], ignore_index=True)

        factor_values = pd.concat([factor_values, dependent_var_data], ignore_index=True)
        logger.info(f"Created dependent_var (ID: {dependent_var}) as copy of return factor")

    logger.info(f"Total rows before date shifting: {len(factor_values)}")
    logger.debug(
        f"Unique dates before shifting: {sorted(factor_values['date'].unique())[:5]} "
        f"... {sorted(factor_values['date'].unique())[-5:]}"
    )

    if return_factor_id is not None:
        shift_mask = factor_values['factor_id'] != dependent_var
    else:
        shift_mask = pd.Series([True] * len(factor_values), index=factor_values.index)

    factor_values.loc[shift_mask, 'date'] = (
        factor_values.loc[shift_mask, 'date'] + pd.offsets.MonthEnd(REPORTING_LAG)
    )

    # Drop start and end dates that are outside the range of the original dates after shifting
    original_min_date = factor_values['date'].min() + pd.offsets.MonthEnd(REPORTING_LAG)
    original_max_date = factor_values['date'].max() - pd.offsets.MonthEnd(REPORTING_LAG)
    factor_values = factor_values[
        (factor_values['date'] >= original_min_date) & (factor_values['date'] <= original_max_date)
    ]

    logger.info("Date shifting complete:")
    logger.info(f"  - {shift_mask.sum():,} observations shifted by {REPORTING_LAG} months")
    logger.info(f"  - {(~shift_mask).sum():,} observations NOT shifted (dependent_var only)")
    logger.debug(
        f"Unique dates after shifting: {sorted(factor_values['date'].unique())[:5]} "
        f"... {sorted(factor_values['date'].unique())[-5:]}"
    )
    logger.info(f"Total rows after date shifting: {len(factor_values)}")

    # Keep ret_1m as simple returns (no log transformation to match R methodology).
    # The R code uses simple returns, not log returns.
    if return_factor_id is not None:
        if LOG_TRANSFORM:
            factor_values.loc[factor_values['factor_id'] == dependent_var, 'value'] = np.log1p(
                factor_values.loc[factor_values['factor_id'] == return_factor_id, 'value']
            )

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Cap price ratios as in the R model
    #
    # Cap price ratios to 0 <= ratio <= 100 to avoid negative values and extremes.
    # For ratio < 0 the stock is much too expensive / the ratio misses context ->
    # replace by 100 instead of 0, i.e. assign the maximum penalty score of 100.
    # This assignment is a ranking convention, not a valuation multiple of 100.
    # Only applied to the factors that also appear in the original R model: PE, PB, PRev.
    # -------------------------------------------------------------------
    test = factor_values.copy()

    price_ratios_id = factors_overview[
        factors_overview['indicator'].str.contains(
            r'^({})'.format('|'.join(PRICE_RATIOS)), case=False, na=False, regex=True
        )
    ]['factor_id'].unique()

    if CAP_PRICE_RATIOS:
        factor_values.loc[(factor_values['factor_id'].isin(price_ratios_id)) & (factor_values['value'] < 0), 'value'] = 100
        factor_values.loc[(factor_values['factor_id'].isin(price_ratios_id)) & (factor_values['value'] > 100), 'value'] = 100

    plt.figure()
    test.loc[(test['factor_id'].isin(price_ratios_id)), 'value'].plot(
        kind='hist', bins=100, title='Distribution of Factor Values before Capping',
        xlabel='Factor Value', ylabel='Frequency'
    )
    save_current_fig(OUTPUT_DIR, "price_ratios_before_capping.png")

    plt.figure()
    factor_values.loc[(factor_values['factor_id'].isin(price_ratios_id)), 'value'].plot(
        kind='hist', bins=100, title='Distribution of Factor Values After Capping',
        xlabel='Factor Value', ylabel='Frequency'
    )
    save_current_fig(OUTPUT_DIR, "price_ratios_after_capping.png")

    # -------------------------------------------------------------------
    # Winsorization
    # -------------------------------------------------------------------
    upper_percentile = 1 - WINSORIZATION_PERCENTILE
    lower_percentile = WINSORIZATION_PERCENTILE
    factors_exclude.append(dependent_var)  # Exclude dependent_var as well

    upper_percentiles = factor_values[~factor_values['factor_id'].isin(factors_exclude)].groupby(
        ['factor_id', 'date']
    )['value'].quantile(upper_percentile).reset_index().rename(columns={'value': 'upper_percentile'})
    lower_percentiles = factor_values[~factor_values['factor_id'].isin(factors_exclude)].groupby(
        ['factor_id', 'date']
    )['value'].quantile(lower_percentile).reset_index().rename(columns={'value': 'lower_percentile'})

    factor_values = factor_values.merge(upper_percentiles, on=['factor_id', 'date'], how='left')
    factor_values = factor_values.merge(lower_percentiles, on=['factor_id', 'date'], how='left')

    mask_upper = (~factor_values['factor_id'].isin(factors_exclude)) & (factor_values['value'] > factor_values['upper_percentile'])
    factor_values.loc[mask_upper, 'value'] = factor_values.loc[mask_upper, 'upper_percentile']

    mask_lower = (~factor_values['factor_id'].isin(factors_exclude)) & (factor_values['value'] < factor_values['lower_percentile'])
    factor_values.loc[mask_lower, 'value'] = factor_values.loc[mask_lower, 'lower_percentile']

    factor_values = factor_values.drop(columns=['upper_percentile', 'lower_percentile'])

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # EBITDA/industry interaction fix
    #
    # Turns these columns technically into an interaction factor with the
    # indicator for whether the company is a Bank or Insurance by Factset
    # classification.
    # -------------------------------------------------------------------
    rel_ind = factors_overview.loc[factors_overview['sheet_name'].isin(['industry_4', 'industry_5']), 'factor_id']
    rel_factors = factors_overview.loc[
        (factors_overview['is_active'] == 1) &
        factors_overview['sheet_name'].str.contains("ebitda", case=False, regex=True, na=False),
        'factor_id'
    ]
    rel_comp = factor_values[
        factor_values['factor_id'].isin(rel_ind) & factor_values['value'] == 1
    ].fm_comp_id.unique()

    logger.info(f"Number of relevant companies: {len(rel_comp)}")
    logger.debug(f"Relevant companies (Bank/Insurance): {list(rel_comp)}")

    # Set ebit values to 0 for relevant factors and companies where value is NaN
    logger.info(f"Number of companies before adjustment: {factor_values['fm_comp_id'].nunique()}")
    logger.info(f"Number of observations before adjustment: {len(factor_values)}")

    factor_values.loc[
        factor_values['factor_id'].isin(rel_factors) &
        factor_values['fm_comp_id'].isin(rel_comp) &
        factor_values['value'].isna(),
        'value'
    ] = 0

    logger.info(f"Number of companies after adjustment: {factor_values['fm_comp_id'].nunique()}")
    logger.info(f"Number of observations after adjustment: {len(factor_values)}")

    # -------------------------------------------------------------------
    # Drop companies and factors again
    # -------------------------------------------------------------------
    # Drop rows of companies without return_id factor assigned
    comp_date_keep = factor_values[(factor_values['factor_id'].isin(return_id))].groupby(
        ['date', 'fm_comp_id']
    ).agg({'value': lambda x: x.isna().any()}).reset_index()
    comp_date_keep = comp_date_keep.loc[comp_date_keep['value'] == False, ['date', 'fm_comp_id']]
    comp_date_keep = comp_date_keep.merge(
        factor_values[['date', 'fm_comp_id']].drop_duplicates(), on=['date', 'fm_comp_id'], how='inner'
    )
    factor_values = factor_values.merge(comp_date_keep, on=['date', 'fm_comp_id'], how='inner')

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # Calculate monthly NA percentage per factor_id across companies
    na_pct_by_factor_month = (
        factor_values
        .groupby(['date', 'factor_id'])['value']
        .apply(lambda x: x.isna().mean() * 100)
        .reset_index(name='na_pct')
        .merge(factors_overview[['factor_id', 'sheet_name']], on='factor_id', how='left')
        .sort_values(['date', 'factor_id'])
    )
    na_pct_pivot = na_pct_by_factor_month.pivot(index='date', columns='factor_id', values='na_pct').sort_index()

    plt.figure()
    ax = na_pct_pivot.plot(figsize=(18, 8), linewidth=1)
    ax.set_title('Monthly NA Percentage per Factor ID (before 50% drop)')
    ax.set_xlabel('Month')
    ax.set_ylabel('NA Percentage (%)')
    ax.legend(title='factor_id', bbox_to_anchor=(1.02, 1), loc='upper left', ncol=1, fontsize=8)
    plt.tight_layout()
    save_current_fig(OUTPUT_DIR, "na_pct_before_50pct_drop.png")

    # Drop factors that have less than 50% values for all of the remaining companies
    logger.info(f"Number of factors before dropping those with less than 50% values: {factor_values['factor_id'].nunique()}")
    comp_id_count = len(comp_keep)
    factor_keep = factor_values[~factor_values['factor_id'].isin(factors_exclude)].groupby(
        'factor_id'
    ).agg({'value': lambda x: x.notnull().sum() / len(x)}).reset_index()

    logger.debug(f"# factors with less than 50% values: {factor_keep.loc[(factor_keep['value'] <= 0.5), 'factor_id'].nunique()}")
    logger.debug(f"# factors with 50-60% values: {factor_keep.loc[(factor_keep['value'] > 0.5) & (factor_keep['value'] <= 0.6), 'factor_id'].nunique()}")
    logger.debug(f"# factors with 60-70% values: {factor_keep.loc[(factor_keep['value'] > 0.6) & (factor_keep['value'] <= 0.7), 'factor_id'].nunique()}")
    logger.debug(f"# factors with 70-80% values: {factor_keep.loc[(factor_keep['value'] > 0.7) & (factor_keep['value'] <= 0.8), 'factor_id'].nunique()}")
    logger.debug(f"# factors with 80-90% values: {factor_keep.loc[(factor_keep['value'] > 0.8) & (factor_keep['value'] <= 0.9), 'factor_id'].nunique()}")
    logger.debug(f"# factors with 90-100% values: {factor_keep.loc[(factor_keep['value'] > 0.9) & (factor_keep['value'] <= 1.0), 'factor_id'].nunique()}")

    factor_drop = factor_keep.loc[factor_keep['value'] <= 0.5, 'factor_id'].unique()
    factor_keep = factor_keep.loc[factor_keep['value'] > 0.5, 'factor_id'].unique()
    factor_values = factor_values[factor_values['factor_id'].isin(factor_keep) | factor_values['factor_id'].isin(factors_exclude)]
    logger.info(f"Number of factors after dropping those with less than 50% values: {factor_values.factor_id.nunique()}")
    logger.debug(f"Dropped factors with less than 50% values: {list(factor_drop)}")

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # Drop factors that have less than 30% values for all of the remaining companies per date
    factor_counts_by_date_and_factor = factor_values.groupby(['date', 'factor_id'])['value'].count().reset_index(name='count')
    num_companies_by_date = factor_values.groupby('date')['fm_comp_id'].nunique().reset_index(name='num_companies')
    factor_counts_by_date_and_factor = factor_counts_by_date_and_factor.merge(num_companies_by_date, on='date')
    factors_to_drop = factor_counts_by_date_and_factor[
        (factor_counts_by_date_and_factor['count'] < 0.3 * factor_counts_by_date_and_factor['num_companies']) &
        (~factor_counts_by_date_and_factor['factor_id'].isin(factors_exclude))
    ][['date', 'factor_id']]
    factor_values = factor_values.merge(factors_to_drop, on=['date', 'factor_id'], how='left', indicator=True)
    factor_values = factor_values[factor_values['_merge'] == 'left_only'].drop(columns=['_merge'])

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # Calculate monthly NA percentage per factor_id across companies
    na_pct_by_factor_month = (
        factor_values
        .groupby(['date', 'factor_id'])['value']
        .apply(lambda x: x.isna().mean() * 100)
        .reset_index(name='na_pct')
        .merge(factors_overview[['factor_id', 'sheet_name']], on='factor_id', how='left')
        .sort_values(['date', 'factor_id'])
    )
    na_pct_pivot = na_pct_by_factor_month.pivot(index='date', columns='factor_id', values='na_pct').sort_index()

    plt.figure()
    ax = na_pct_pivot.plot(figsize=(18, 8), linewidth=1)
    ax.set_title('Monthly NA Percentage per Factor ID (after 30% drop)')
    ax.set_xlabel('Month')
    ax.set_ylabel('NA Percentage (%)')
    ax.legend(title='factor_id', bbox_to_anchor=(1.02, 1), loc='upper left', ncol=1, fontsize=8)
    plt.tight_layout()
    save_current_fig(OUTPUT_DIR, "na_pct_after_30pct_drop.png")

    # Drop factors with std dev. <= 1e-10 for all of the remaining companies
    std_dev_by_factor = factor_values.groupby('factor_id')['value'].std().reset_index(name='std_dev')
    factors_with_zero_std_dev = std_dev_by_factor[std_dev_by_factor['std_dev'] <= 1e-10]['factor_id'].unique()
    factor_values = factor_values[~factor_values['factor_id'].isin(factors_with_zero_std_dev)]
    logger.debug(f"Factors dropped due to zero std dev: {list(factors_with_zero_std_dev)}")

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # Drop companies that have less than 50% values for all of the remaining factors
    logger.info(f"Number of companies before dropping those with less than 50% values: {factor_values['fm_comp_id'].nunique()}")
    comp_id_count = len(comp_keep)
    date_start = factor_values.groupby('fm_comp_id')['date'].min()
    comp_keep = factor_values[~factor_values['factor_id'].isin(factors_exclude)].groupby(
        'fm_comp_id'
    ).agg({'value': lambda x: x.notnull().sum() / len(x)}).reset_index()
    comp_drop = comp_keep.loc[comp_keep['value'] <= 0.5, 'fm_comp_id'].unique()
    comp_keep = comp_keep.loc[comp_keep['value'] > 0.5, 'fm_comp_id'].unique()
    factor_values = factor_values[factor_values['fm_comp_id'].isin(comp_keep)]
    logger.info(f"Number of companies after dropping those with less than 50% values: {factor_values.fm_comp_id.nunique()}")
    logger.debug(f"Dropped companies with less than 50% values: {list(comp_drop)}")

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Identify indicator/binary factors (country, industry, and any string-derived
    # dummy indicators). These need a separate variance-scaled ("lasso") version
    # later, so stash their raw (pre-standardization) values now, before the
    # standardization below overwrites factor_values['value'] in place.
    # -------------------------------------------------------------------
    indicator_ids = factors_overview[factors_overview['unit'] == 'binary']['factor_id'].unique().tolist()
    raw_indicator_values = factor_values[
        factor_values['factor_id'].isin(indicator_ids)
    ][['date', 'factor_id', 'fm_comp_id', 'value']].copy()

    logger.info(f"Number of indicator/binary factors: {len(indicator_ids)}")
    logger.info(f"Number of raw indicator observations stashed: {len(raw_indicator_values):,}")

    # -------------------------------------------------------------------
    # Standardizing
    #
    # We implement an additional column called "model" to indicate what
    # standardization is performed. Since OLS is scale invariant, "all" refers
    # to OLS and Ridge and receives standard-deviation scaling (subtract mean,
    # divide by std). "all" also refers to lasso if there is no duplicate of
    # the date x factor_id x fm_comp_id combination. For rows where "model" is
    # "lasso" we use a variance-scaled version. See Larsson & Wallin 2025.
    #
    # Standardize each factor for each timestep individually (except the
    # dependent variable). Industry/country indicators (and other binary
    # dummies) are ALSO standardized here (z-scored) - the correct scaling for
    # OLS (scale-invariant) and Ridge (whose bias-free scaling for a binary
    # feature is standard deviation scaling). The Lasso variant is built
    # separately below from the raw (pre-standardization) values stashed above.
    # -------------------------------------------------------------------
    logger.info("Standardizing factors by timestep...")

    factors_to_standardize = factor_values[factor_values['factor_id'] != dependent_var].factor_id.unique()

    logger.info(f"Total factors: {len(factor_values['factor_id'].unique())}")
    logger.info(f"Factors to standardize: {len(factors_to_standardize)}")
    logger.info(f"Excluded: dependent var ({dependent_var}) only")

    standardize_mask = factor_values['factor_id'].isin(factors_to_standardize)

    subset = factor_values.loc[standardize_mask, ['date', 'factor_id', 'value']].copy()
    grouped = subset.groupby(['date', 'factor_id'])['value']

    means = grouped.transform('mean')
    stds = grouped.transform('std')
    counts = grouped.transform('count')

    valid_mask = subset['value'].notna() & (counts > 1) & stds.notna() & (stds > 0)

    subset.loc[valid_mask, 'value'] = (
        (subset.loc[valid_mask, 'value'] - means[valid_mask]) / stds[valid_mask]
    )

    factor_values.loc[standardize_mask, 'value'] = subset['value'].values

    logger.info("Standardization complete!")
    sample_factor = factors_to_standardize[0]
    sample_date = factor_values['date'].unique()[0]
    sample_values = factor_values[
        (factor_values['factor_id'] == sample_factor) & (factor_values['date'] == sample_date)
    ]['value']
    logger.debug(
        f"Verification for sample factor {sample_factor}, date {sample_date}: "
        f"mean={sample_values.mean():.6f} (should be ~0), std={sample_values.std():.6f} (should be ~1)"
    )

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Standardize the indicator factors in accordance to the model
    #
    # Tag all currently standardized rows as the 'all' model variant (shared by
    # OLS and Ridge - OLS is scale-invariant, and Ridge's bias-free indicator
    # scaling coincides with ordinary standardization, which is what
    # factor_values['value'] holds right now).
    # -------------------------------------------------------------------
    factor_values['model'] = 'all'

    # Build the Lasso-specific variant of the indicator/binary factors: variance
    # scaling s_j = q_j*(1-q_j), computed per (date, factor_id) from the RAW
    # pre-standardization values stashed in raw_indicator_values, per Larsson &
    # Wallin (2025) Theorem 3.1/D.4.
    lasso_indicator_values = raw_indicator_values.copy()

    grouped_raw = lasso_indicator_values.groupby(['date', 'factor_id'])['value']
    q = grouped_raw.transform('mean')          # class balance (proportion of ones)
    denom = q * (1 - q)                        # variance scaling factor

    valid = lasso_indicator_values['value'].notna() & (denom > 1e-10)
    lasso_indicator_values.loc[valid, 'value'] = (
        (lasso_indicator_values.loc[valid, 'value'] - q[valid]) / denom[valid]
    )
    # Rows with a near-constant factor-date (denom <= 1e-10) or missing raw
    # value are left as NaN here; they'll be filled with 0 later by the same
    # "Replace remaining NAN with 0" step that handles the 'all' variant,
    # keeping NaN handling consistent across variants.
    lasso_indicator_values.loc[~valid, 'value'] = np.nan

    # Restrict to (date, factor_id, fm_comp_id) combinations that survived all
    # of the filtering/dropping steps performed above by inner-joining against
    # the current 'all' rows in factor_values.
    lasso_indicator_values = lasso_indicator_values.merge(
        factor_values.loc[factor_values['model'] == 'all', ['date', 'factor_id', 'fm_comp_id']],
        on=['date', 'factor_id', 'fm_comp_id'],
        how='inner'
    )
    lasso_indicator_values['model'] = 'lasso'

    factor_values = pd.concat([factor_values, lasso_indicator_values], ignore_index=True)

    logger.info(f"Number of rows tagged 'all':   {(factor_values['model'] == 'all').sum():,}")
    logger.info(f"Number of rows tagged 'lasso': {(factor_values['model'] == 'lasso').sum():,}")
    logger.info(f"Total rows in factor_values:   {len(factor_values):,}")

    # Verification: every indicator/binary factor should now have exactly one
    # 'all' and one 'lasso' row per (date, fm_comp_id); every other factor
    # should have exactly one 'all' row only (and no 'lasso' row).
    model_tags = (
        factor_values
        .groupby(['date', 'factor_id', 'fm_comp_id'])['model']
        .apply(lambda x: tuple(sorted(x)))
        .reset_index(name='models_present')
    )

    indicator_tags = model_tags[model_tags['factor_id'].isin(indicator_ids)]
    non_indicator_tags = model_tags[~model_tags['factor_id'].isin(indicator_ids)]

    logger.debug(
        "Indicator factors - combinations of model tags present (expect only ('all', 'lasso')):\n"
        f"{indicator_tags['models_present'].value_counts()}"
    )
    logger.debug(
        "Non-indicator factors - combinations of model tags present (expect only ('all',)):\n"
        f"{non_indicator_tags['models_present'].value_counts()}"
    )

    # Spot check: for one country/industry indicator, confirm 'all' is
    # standardized (mean ~0, std ~1) while 'lasso' is variance-scaled (not std ~1).
    sample_indicator = indicator_ids[0]
    sample_date = factor_values['date'].unique()[0]
    for tag in ['all', 'lasso']:
        vals = factor_values[
            (factor_values['factor_id'] == sample_indicator) &
            (factor_values['date'] == sample_date) &
            (factor_values['model'] == tag)
        ]['value']
        logger.debug(
            f"Factor {sample_indicator}, Date {sample_date}, model='{tag}': "
            f"mean={vals.mean():.6f}, std={vals.std():.6f}, n={len(vals)}"
        )

    # -------------------------------------------------------------------
    # Company and factor availability over time
    #
    # NOTE: filtered to model=='all' - factor_values now has duplicate rows
    # (model 'all' vs 'lasso') for indicator/binary factors, so unfiltered
    # counts/stats from here on would double-count those factors/companies/
    # observations.
    # -------------------------------------------------------------------
    logger.info(
        "Number of unique companies included over entire time period: "
        f"{factor_values[factor_values['model'] == 'all']['fm_comp_id'].nunique()}"
    )

    plt.figure()
    factor_values[factor_values['model'] == 'all'].groupby('date').agg(
        {'fm_comp_id': lambda x: x.nunique()}
    ).reset_index().rename(columns={'fm_comp_id': 'num_companies'}).sort_values(
        'date', ascending=False
    ).set_index('date').plot()
    save_current_fig(OUTPUT_DIR, "num_companies_over_time.png")

    logger.info(
        "Number of unique factors included over entire time period: "
        f"{factor_values[factor_values['model'] == 'all']['factor_id'].nunique() - 1}"
    )

    # Drop factors that have std of values less than 1e-10 for any of the
    # remaining companies. NOTE: filtered to model=='all' to avoid mixing the
    # 'all' and 'lasso' scaling variants of indicator/binary factors together
    # in the std calculation.
    factor_values_all = factor_values[factor_values['model'] == 'all']
    std_drop = factor_values_all.groupby(['factor_id', 'date']).agg(
        {'value': lambda x: (x.std() > 1e-10)}
    ).reset_index()
    std_drop_id = std_drop[std_drop['value'] == False][['date', 'factor_id']]
    factor_count_time = factor_values_all[
        ~factor_values_all.set_index(['factor_id', 'date']).index.isin(
            std_drop_id.set_index(['factor_id', 'date']).index
        )
    ]
    logger.info(f"Number of unique factors with std included over entire time period: {factor_count_time['factor_id'].nunique()}")
    logger.debug(
        "Factors excluded due to std < 1e-10 for any factor: "
        f"{factors_overview[factors_overview['factor_id'].isin(list(set(factor_values_all['factor_id'].unique()) - set(factor_count_time['factor_id'].unique())))][['factor_id', 'sheet_name']].values.tolist()}"
    )

    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    sorted_dates = sorted(factor_count_time['date'].unique())
    factor_count = []
    missing_factors = []
    appearing_factors = []
    all_factors = factor_count_time['factor_id'].unique()

    for t_idx in range(len(sorted_dates) - 1):
        current_date = sorted_dates[t_idx]
        next_date = sorted_dates[t_idx + 1]
        current_feature_cols = factor_count_time[factor_count_time['date'] == current_date].factor_id.unique()
        if next_date is not None:
            next_feature_cols = factor_count_time[factor_count_time['date'] == next_date].factor_id.unique()
        else:
            next_feature_cols = current_feature_cols  # If no next date, keep current features

        feature_cols = [factor for factor in current_feature_cols if factor in next_feature_cols]
        factor_count.append(len(feature_cols))
        factor_count_time[factor_count_time['date'] == current_date] = factor_count_time[
            (factor_count_time['date'] == current_date) & (factor_count_time['factor_id'].isin(feature_cols))
        ]
        missing_factors.append(list(set(all_factors) - set(feature_cols)))
        appearing_factors.append(list(current_feature_cols))

    plt.figure()
    plt.plot(sorted_dates[:-1], factor_count)
    save_current_fig(OUTPUT_DIR, "factor_count_over_time.png")

    # Flatten once and count occurrences of each missing factor_id
    missing_counts = (
        pd.Series(itertools.chain.from_iterable(missing_factors), dtype="int64")
        .value_counts()
        .rename_axis("factor_id")
        .reset_index(name="missing_count")
    )
    missing_factor_ids = missing_counts["factor_id"].tolist()
    missing_factors_summary = (
        factors_overview.loc[:, ["factor_id", "sheet_name"]]
        .merge(missing_counts, on="factor_id", how="inner")
        .sort_values(["missing_count", "factor_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    logger.debug(f"Missing factors summary:\n{missing_factors_summary}")

    # Flatten once and count occurrences of each appearing factor_id
    appearing_counts = (
        pd.Series(itertools.chain.from_iterable(appearing_factors), dtype="int64")
        .value_counts()
        .rename_axis("factor_id")
        .reset_index(name="appearing_count")
    )
    appearing_factor_ids = appearing_counts["factor_id"].tolist()
    appearing_factors_summary = (
        factors_overview.loc[:, ["factor_id", "sheet_name"]]
        .merge(appearing_counts, on="factor_id", how="inner")
        .sort_values(["appearing_count", "factor_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    logger.debug(f"Appearing factors summary:\n{appearing_factors_summary}")

    # NOTE (from original notebook analysis): factors get dropped here because
    # of country indicators (no companies from that country at certain dates),
    # the dependent var (due to the date shift), and tgt_price (missing for one
    # date) - i.e. these drops are none used/expected factors, not a bug.
    logger.info(f"Number of remaining rows: {len(factor_values)}")
    logger.info(f"Number of remaining factors: {len(factor_values['factor_id'].unique()) - 1}")  # Subtract 1 for the dependent variable
    logger.info(f"Number of remaining companies: {len(factor_values['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Verify if missing data is Missing Completely At Random (MCAR)
    #
    # Test: Does missingness in a factor correlate with values in other factors
    # or company characteristics?
    # NOTE: filtered to model=='all' - factor_values now has duplicate rows
    # (model 'all' vs 'lasso') for indicator/binary factors, so all missingness
    # stats from here on are computed on the 'all' variant only to avoid
    # double-counting.
    # -------------------------------------------------------------------
    logger.info("=" * 80)
    logger.info("MISSING DATA ANALYSIS (MCAR Verification)")
    logger.info("=" * 80)

    factor_values_all = factor_values[factor_values['model'] == 'all']

    missingness_by_factor = factor_values_all.groupby('factor_id').agg({
        'value': lambda x: x.isna().sum() / len(x) * 100
    }).rename(columns={'value': 'missing_pct'}).reset_index()

    missingness_by_factor = missingness_by_factor.merge(
        factors_overview[['factor_id', 'sheet_name', 'type', 'factor_group']],
        on='factor_id',
        how='left'
    )

    logger.info("Missingness Statistics:")
    logger.info(f"  Factors with >50% missing: {(missingness_by_factor['missing_pct'] > 50).sum()}")
    logger.info(f"  Factors with >30% missing: {(missingness_by_factor['missing_pct'] > 30).sum()}")
    logger.info(f"  Mean missingness across factors: {missingness_by_factor['missing_pct'].mean():.2f}%")

    # Test 1: Missingness by company size (proxy: per-company missingness rate)
    logger.info("Test 1: Missingness Pattern by Company")
    company_missingness = factor_values_all.groupby('fm_comp_id').agg({
        'value': lambda x: x.isna().sum() / len(x) * 100
    }).rename(columns={'value': 'missing_pct'})
    logger.debug(f"Company missingness distribution:\n{company_missingness['missing_pct'].describe()}")

    # Test 2: Missingness by time (are recent periods less missing?)
    logger.info("Test 2: Missingness Pattern Over Time")
    time_missingness = factor_values_all.groupby('date').agg({
        'value': lambda x: x.isna().sum() / len(x) * 100
    }).rename(columns={'value': 'missing_pct'})
    early_mean = time_missingness.head(5)['missing_pct'].mean()
    recent_mean = time_missingness.tail(5)['missing_pct'].mean()
    logger.info(f"  Early period (first 5 dates) mean: {early_mean:.2f}%")
    logger.info(f"  Recent period (last 5 dates) mean: {recent_mean:.2f}%")
    logger.info(f"  Trend: {'Improving' if recent_mean < early_mean else 'Worsening or Stable'}")

    # Test 3: Correlations between missingness indicators
    logger.info("Test 3: Missingness Correlation Between Factors")
    top_missing_factors = missingness_by_factor.nlargest(10, 'missing_pct')['factor_id'].values

    if len(top_missing_factors) > 1:
        missingness_wide = factor_values_all[factor_values_all['factor_id'].isin(top_missing_factors)].copy()
        missingness_wide['is_missing'] = missingness_wide['value'].isna().astype(int)

        missingness_pivot = missingness_wide.pivot_table(
            index=['fm_comp_id', 'date'],
            columns='factor_id',
            values='is_missing'
        )

        miss_corr = missingness_pivot.corr()

        high_miss_corr = []
        for i in range(len(miss_corr.columns)):
            for j in range(i + 1, len(miss_corr.columns)):
                corr_val = miss_corr.iloc[i, j]
                if abs(corr_val) > 0.5:
                    high_miss_corr.append((miss_corr.columns[i], miss_corr.columns[j], corr_val))

        if len(high_miss_corr) > 0:
            logger.info(f"Found {len(high_miss_corr)} pairs with correlated missingness (|r| > 0.5) - "
                        "this suggests missingness is NOT completely random (violates MCAR)")
            for f1, f2, corr in sorted(high_miss_corr, key=lambda x: -abs(x[2])):
                logger.debug(f"  Factor {f1} <-> Factor {f2}: r = {corr:.3f}")
        else:
            logger.info("No strong missingness correlations found")

    # Test 4: Missingness by factor type
    logger.info("Test 4: Missingness Pattern by Factor Type")
    type_missingness = missingness_by_factor.groupby('type')['missing_pct'].agg(['mean', 'median', 'count'])
    logger.debug(f"{type_missingness}")

    # Test 5: Missingness by factor group
    logger.info("Test 5: Missingness Pattern by Factor Group")
    group_missingness = missingness_by_factor.groupby('factor_group')['missing_pct'].agg(['mean', 'median', 'count'])
    logger.debug(f"{group_missingness}")

    # NOTE (from original notebook analysis): most missingness appears in EST
    # factors, GROWTH and SENTIMENT factor groups, and some outliers in company
    # availability (max around 40%).
    logger.info("AI CONCLUSION: If missingness is systematic (correlated with company size, "
                "time, or other factors), filling with mean (0 for standardized data) may "
                "introduce bias. Consider: (1) multiple imputation methods, (2) including "
                "missingness indicators as features, (3) models that handle missing data "
                "natively (e.g. XGBoost).")

    # -------------------------------------------------------------------
    # Replace remaining NaN with 0 (cross-sectional mean, since data is
    # standardized)
    # -------------------------------------------------------------------
    mask_missing = factor_values['value'].isna()
    factor_values.loc[mask_missing, 'value'] = 0
    logger.info(f"Filled {mask_missing.sum():,} remaining NaN values with 0")

    # =====================================================================
    # UPLOAD fm_input__edited_for_reg_regression TABLE (based on a_main.py pattern)
    # =====================================================================
    # NOTE: 'model' (varchar) is part of the primary key on
    # fm_input__edited_for_reg_regression (date, factor_id, fm_comp_id, model),
    # which allows the 'all' and 'lasso' rows for indicator/binary factors to
    # coexist instead of overwriting each other via ON DUPLICATE KEY UPDATE.
    logger.info("=" * 80)
    logger.info("UPLOADING EDITED FACTOR VALUES TO DATABASE")
    logger.info("=" * 80)

    logger.info("Preparing fm_input__edited_for_reg_regression data for upload...")

    factor_values_upload = factor_values.copy()
    current_timestamp = datetime.now()

    logger.info("... Cleaning and validating data...")

    initial_count = len(factor_values_upload)

    # 1. Remove rows with null primary key columns (following a_main.py pattern).
    # 'model' (varchar) is part of the primary key, so it must also be non-null
    # for every row (it's set to 'all'/'lasso' for all rows above, so this
    # should not remove any rows in practice).
    factor_values_upload = factor_values_upload.dropna(subset=['factor_id', 'fm_comp_id', 'date', 'model'])
    logger.info(f"  Removed {initial_count - len(factor_values_upload):,} rows with null primary keys")

    # 2. Remove rows where the fm_comp_id primary key is zero (following
    # a_main.py pattern). NOTE: factor_id == 0 is intentionally kept here -
    # it's the reserved factor_id used for the dependent variable, so it must
    # NOT be filtered out along with genuinely invalid zero factor_ids.
    before_zero_removal = len(factor_values_upload)
    factor_values_upload = factor_values_upload[factor_values_upload['fm_comp_id'] != 0]
    if before_zero_removal > len(factor_values_upload):
        logger.info(f"  Removed {before_zero_removal - len(factor_values_upload):,} rows with zero primary keys")

    # 3. Remove rows with null values (following a_main.py pattern)
    before_null_removal = len(factor_values_upload)
    factor_values_upload = factor_values_upload.dropna(subset=['value'])
    if before_null_removal > len(factor_values_upload):
        logger.info(f"  Removed {before_null_removal - len(factor_values_upload):,} rows with null values")

    # 4. Convert data types properly
    factor_values_upload['factor_id'] = factor_values_upload['factor_id'].astype(int)
    factor_values_upload['fm_comp_id'] = factor_values_upload['fm_comp_id'].astype(int)
    factor_values_upload['date'] = pd.to_datetime(factor_values_upload['date'])
    factor_values_upload['value'] = factor_values_upload['value'].astype(float)
    # 'model' is a varchar primary-key column in the DB - ensure it's a plain
    # Python str before upload.
    factor_values_upload['model'] = factor_values_upload['model'].astype(str)

    # 5. Add update timestamp
    factor_values_upload['update_timestamp'] = current_timestamp

    logger.info("Data cleaning completed")
    logger.info(f"  - Initial records: {initial_count:,}")
    logger.info(f"  - Records after cleaning: {len(factor_values_upload):,}")
    logger.info(f"  - Records removed: {initial_count - len(factor_values_upload):,}")

    logger.info(f"Uploading {len(factor_values_upload):,} records to 'fm_input__edited_for_reg_regression' table...")

    try:
        with db_conn.begin() as conn:
            factor_values_upload.to_sql(
                name='fm_input__edited_for_reg_regression',
                con=conn,
                index=False,
                if_exists='append',
                chunksize=4096,
                method=insert_on_duplicate
            )

        logger.info(f"Successfully uploaded {len(factor_values_upload):,} records to 'fm_input__edited_for_reg_regression' table")
        logger.info("=" * 80)
        logger.info("DATABASE UPLOAD COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"Summary: Factor Values: {len(factor_values_upload):,} records")
        logger.info(f"Timestamp: {current_timestamp}")
        logger.info("Note: Duplicate records (based on primary keys) have been updated with the "
                    "newest values. The update_timestamp tracks the last update.")

    except Exception as e:
        logger.error(f"Error uploading data: {str(e)}")
        logger.debug(f"DataFrame shape: {factor_values_upload.shape}")
        logger.debug(f"Columns: {list(factor_values_upload.columns)}")
        logger.debug(f"Data types:\n{factor_values_upload.dtypes}")
        logger.debug(f"First row:\n{factor_values_upload.iloc[0]}")
        raise

    # =====================================================================
    # UPLOAD fm_attr__factors_overview_edited_for_reg_regression TABLE
    #
    # factors_overview was extended earlier with rows for every indicator/dummy
    # variable created from string/categorical factors, and with a row for the
    # dependent variable (reserved factor_id = dependent_var). Before
    # uploading, restrict it to exactly the factor_ids that ended up in the
    # final factor_values (i.e. the ones actually used/uploaded above) - this
    # drops any indicator/original factor rows that were filtered out along
    # the way (e.g. dropped for low coverage, zero variance, etc.), so the two
    # uploaded tables stay consistent with each other.
    # =====================================================================
    logger.info("=" * 80)
    logger.info("PREPARING EDITED FACTORS_OVERVIEW FOR UPLOAD")
    logger.info("=" * 80)

    final_factor_ids = factor_values['factor_id'].unique()
    factors_overview_upload = factors_overview[factors_overview['factor_id'].isin(final_factor_ids)].copy()

    logger.info(f"Factor ids in final factor_values: {len(final_factor_ids)}")
    logger.info(f"Matching rows in factors_overview: {len(factors_overview_upload)}")

    missing_from_overview = set(final_factor_ids) - set(factors_overview_upload['factor_id'])
    if missing_from_overview:
        logger.warning(
            f"{len(missing_from_overview)} factor_id(s) in factor_values have no matching row "
            f"in factors_overview: {sorted(missing_from_overview)}"
        )

    # Sanity check: dependent variable and at least one dummy indicator factor
    # should be present in the upload set.
    assert dependent_var in factors_overview_upload['factor_id'].values, \
        "dependent_var is missing from factors_overview_upload!"
    logger.info(f"Dependent variable (factor_id={dependent_var}) present in upload set")

    n_indicator_type = (factors_overview_upload['type'] == 'indicator').sum()
    logger.info(f"Dummy indicator factors (type == 'indicator') present in upload set: {n_indicator_type}")

    factors_overview_upload['update_timestamp'] = current_timestamp

    logger.info(f"Uploading {len(factors_overview_upload):,} records to "
                "'fm_attr__factors_overview_edited_for_reg_regression' table...")

    try:
        with db_conn.begin() as conn:
            factors_overview_upload.to_sql(
                name='fm_attr__factors_overview_edited_for_reg_regression',
                con=conn,
                index=False,
                if_exists='append',
                chunksize=4096,
                method=insert_on_duplicate
            )

        logger.info(f"Successfully uploaded {len(factors_overview_upload):,} records to "
                    "'fm_attr__factors_overview_edited_for_reg_regression' table")
        logger.info(f"Timestamp: {current_timestamp}")

    except Exception as e:
        logger.error(f"Error uploading data: {str(e)}")
        logger.debug(f"DataFrame shape: {factors_overview_upload.shape}")
        logger.debug(f"Columns: {list(factors_overview_upload.columns)}")
        logger.debug(f"Data types:\n{factors_overview_upload.dtypes}")
        logger.debug(f"First row:\n{factors_overview_upload.iloc[0]}")
        raise


if __name__ == "__main__":
    main()
