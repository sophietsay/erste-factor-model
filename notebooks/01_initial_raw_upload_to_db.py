"""
Standalone script version of 01_initial_raw_upload_to_db.ipynb.

Loads raw factor data from Excel workbooks under ../data/Data, computes derived
factors (special pct-change / CAGR / rolling average, mcap_pct_region),
runs missing-data / edge-case diagnostics (saved as chart images), and
uploads the attribute tables plus the long-format raw factor panel to the
ResearchFactorModel database.

Charts and the run log are written to ./output/01/.
"""

import os
import re
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd

from util import (
    special_pctchg,
    special_cagr,
    insert_on_duplicate,
    load_db_config,
    get_db_engine,
    setup_logger,
    save_current_fig,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data", "Data")   # Erste Excel inputs, local only (see data/README.md)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "01")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger = setup_logger("nb01", os.path.join(OUTPUT_DIR, "01.log"))

    # -------------------------------------------------------------------
    # Load data from xlsx, add country and industry dummies
    # -------------------------------------------------------------------
    companies = pd.read_excel(os.path.join(DATA_DIR, "attributes.xlsx"), sheet_name="companies")
    companies = companies.rename(columns={col: col.lower() for col in companies.columns})

    sector_cols = ['icbic', 'icbin', 'icbim', 'icbssc', 'icbssn', 'icbssm', 'icbsc', 'icbsn', 'icbsm']
    non_sector_cols_with_codes = ['fm_comp_id', 'fm_comp_name', 'fm_comp_name_short', 'factset_code',
                                  'hq_country_iso2', 'ipo_country_iso2', 'aggr_country_iso2', 'isin',
                                  'geogc', 'geogn', 'coinn', 'coinc', 'codon', 'codoc', 'icbsc',
                                  'fx_fund', 'fx_hq_local', 'fx_ipo_local', 'factset_gen_ind_id']

    sectors = companies[sector_cols].drop_duplicates().dropna().sort_values(by=['icbsc'])
    logger.debug(f"sectors preview:\n{sectors.head()}")

    companies = companies[non_sector_cols_with_codes]
    logger.debug(f"companies preview:\n{companies.head()}")

    countries = pd.read_excel(os.path.join(DATA_DIR, "attributes.xlsx"), sheet_name="countries")
    countries = countries.rename(columns={col: col.lower() for col in countries.columns})
    countries = countries.drop(columns=['fx_currency'])
    logger.debug(f"countries preview:\n{countries.head()}")

    factors_overview = pd.read_excel(os.path.join(DATA_DIR, "attributes.xlsx"), sheet_name="Factors_Overview")
    factors_overview = factors_overview.rename(columns={col: col.lower() for col in factors_overview.columns})
    logger.debug(f"factors_overview preview:\n{factors_overview.head()}")

    # -------------------------------------------------------------------
    # Process raw factor files and build the long-format df_all panel
    # -------------------------------------------------------------------
    factor_groups = [factor_group.lower() + "_raw" for factor_group in set(factors_overview['factor_group'].to_list())]

    df_all = pd.DataFrame(columns=["date", "factor_id", "fm_comp_id", "value", "is_extreme"])

    for group in factor_groups:
        file_path = os.path.join(DATA_DIR, group + ".xlsx")
        factor_names = factors_overview[factors_overview['factor_group'].str.lower() == group.replace("_raw", "")]['sheet_name'].to_list()
        factor_names = [factor for factor in factor_names if factor != "mcap_pct_region"]

        for factor in factor_names:
            logger.debug(f"... Processing factor: {factor}  ...")
            df = pd.read_excel(file_path, sheet_name=factor, skiprows=6, converters={'Date': str})
            df["Date"] = pd.to_datetime(df['Date'], format='%Y%m%d').apply(lambda x: x + pd.offsets.MonthEnd(0))
            df = df.rename(columns={"Date": "date"})
            df = df.sort_values("date", ascending=True)

            if factors_overview[factors_overview['sheet_name'] == factor]['calc_status'].values[0] == "RAW":
                if bool(re.search(r"yoy", factor, re.IGNORECASE)):
                    df.set_index("date", inplace=True)
                    df = special_pctchg(df)
                    df = df[12:]
                    df.reset_index(inplace=True)

                if bool(re.search(r"cagr", factor, re.IGNORECASE)):
                    df.set_index("date", inplace=True)
                    df = special_cagr(df)
                    df = df[60:]
                    df.reset_index(inplace=True)

                if bool(re.search(r"_avg", factor, re.IGNORECASE)):
                    df.set_index("date", inplace=True)
                    df = df.rolling(window=60, min_periods=1).mean()
                    df = df[60:]
                    df.reset_index(inplace=True)

            # Missing data matrix visualization for this factor
            ax = msno.matrix(df)
            ax.set_title(f"Missing data matrix for sheet: {factor}")
            safe_factor = re.sub(r"[^A-Za-z0-9_.-]+", "_", factor)
            save_current_fig(OUTPUT_DIR, f"missing_matrix_{safe_factor}.png")

            df = df.melt(id_vars=["date"], var_name="fm_comp_id", value_name="value", ignore_index=True)
            df["factor_id"] = factors_overview[factors_overview['sheet_name'] == factor]['factor_id'].values[0]

            # Flag extreme values (infinities) before replacing them
            df['is_extreme'] = df['value'].isin([np.inf, -np.inf])

            # Replace infinities with +/-100 (representing +/-100% change)
            df.loc[df['value'] == np.inf, 'value'] = 100
            df.loc[df['value'] == -np.inf, 'value'] = -100

            df = df.dropna(subset=["value"])
            df_all = pd.concat([df_all, df], ignore_index=True)

    company_mapping = companies.set_index('factset_code')['fm_comp_id'].to_dict()
    df_all['fm_comp_id'] = df_all['fm_comp_id'].map(company_mapping)

    # Check for NaN
    nan_date_rows = df_all[df_all['date'].isna()]
    if not nan_date_rows.empty:
        logger.warning(f"Rows with NaN date:\n{nan_date_rows}")
    logger.info(f"Total rows in df_all: {len(df_all):,}")
    logger.info(f"Total unique factors: {df_all['factor_id'].nunique()}")
    logger.info(f"Number of companies: {len(df_all['fm_comp_id'].unique())}")

    # -------------------------------------------------------------------
    # Add factor mcap_pct_region (market cap as % of region's total mcap (per date))
    # -------------------------------------------------------------------
    mcap_factor_id = factors_overview[factors_overview['sheet_name'] == "mcap"]["factor_id"].values[0]
    mcap_pct_region_factor_id = factors_overview[factors_overview['sheet_name'] == "mcap_pct_region"]["factor_id"].values[0]

    mcap_df = df_all.loc[df_all["factor_id"] == mcap_factor_id, ["date", "fm_comp_id", "value"]].copy()
    mcap_df["value"] = pd.to_numeric(mcap_df["value"], errors="coerce")
    mcap_df = mcap_df.dropna(subset=["value"])

    country_mapping = companies.set_index('fm_comp_id')['aggr_country_iso2'].to_dict()
    for comp_id in df_all['fm_comp_id'].unique():
        # Get the country for this company
        comp_country = country_mapping.get(comp_id)
    mcap_df["country_iso2"] = mcap_df["fm_comp_id"].map(country_mapping)
    mcap_df = mcap_df.dropna(subset=["country_iso2"])

    country_total_mcap = mcap_df.groupby(["date", "country_iso2"])["value"].transform("sum")
    mcap_df["value"] = np.where(country_total_mcap != 0, 100 * mcap_df["value"] / country_total_mcap, np.nan)

    mcap_pct_region_df = mcap_df[["date", "fm_comp_id", "value"]].copy()
    mcap_pct_region_df["factor_id"] = mcap_pct_region_factor_id
    mcap_pct_region_df["is_extreme"] = False
    mcap_pct_region_df = mcap_pct_region_df[["date", "factor_id", "fm_comp_id", "value", "is_extreme"]]

    df_all = pd.concat([df_all, mcap_pct_region_df], ignore_index=True)

    logger.info(f"Added factor_id={mcap_pct_region_factor_id} (mcap_pct_region)")
    logger.info(f"Rows added: {len(mcap_pct_region_df):,}")

    # -------------------------------------------------------------------
    # Evaluating edge case values
    # -------------------------------------------------------------------
    problematic_comp = df_all[pd.to_numeric(df_all['value'], errors='coerce').abs() == 99999999].fm_comp_id.unique()
    logger.debug(f"Problematic companies (value.abs() == 99999999): {list(problematic_comp)}")
    logger.info(f"Problematic companies (value.abs() == 99999999): {len(problematic_comp)}")

    extreme_company = df_all[df_all['is_extreme'] == True].fm_comp_id.unique()
    logger.debug(f"Extreme companies (is_extreme == True): {list(extreme_company)}")
    logger.info(f"Extreme companies (is_extreme == True): {len(extreme_company)}")

    factor = "rev_yoy_hist_ltm"
    group = "growth_raw"
    file_path = os.path.join(DATA_DIR, group + ".xlsx")

    df = pd.read_excel(file_path, sheet_name=factor, skiprows=6, converters={'Date': str})
    df["Date"] = pd.to_datetime(df['Date'], format='%Y%m%d').apply(lambda x: x + pd.offsets.MonthEnd(0))
    df = df.sort_values("Date", ascending=True)
    df.set_index("Date", inplace=True)
    df = special_pctchg(df)
    df = df[12:]
    logger.debug(f"{df.describe().loc['max'][df.describe().loc['max'] >= 214]}")

    df_max = df.describe().loc['max']

    plt.figure()
    plt.plot(df_max)
    plt.title("df")
    plt.xlabel("Company")
    plt.ylabel("Max Value")
    save_current_fig(OUTPUT_DIR, "edge_case_max_values.png")

    plt.figure()
    plt.plot(df)
    plt.xlabel("Date")
    plt.title("Growth Sales LTM in Percent")
    plt.ylabel("Percent")
    plt.ylim(df.min().min(), 100000)
    save_current_fig(OUTPUT_DIR, "growth_sales_ltm_pct.png")

    # -------------------------------------------------------------------
    # Missingness over time of estimate based factors
    # -------------------------------------------------------------------
    est_factors = [2, 5, 11, 13, 15, 23, 30, 31]

    all_companies = pd.Index(df_all["fm_comp_id"].dropna().unique())
    all_dates = pd.Index(df_all["date"].dropna().unique())

    obs = (
        df_all.loc[df_all["factor_id"].isin(est_factors), ["date", "fm_comp_id", "factor_id"]]
        .dropna(subset=["date", "fm_comp_id", "factor_id"])
        .drop_duplicates()
    )

    avail_counts = (
        obs.groupby(["date", "factor_id"])["fm_comp_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=all_dates, columns=est_factors, fill_value=0)
    )

    missing_factor_counts = (len(all_companies) - avail_counts).astype(int)
    missing_factor_counts.columns = [f"Factor_{fid}" for fid in missing_factor_counts.columns]

    avail_any_counts = (
        obs.groupby("date")["fm_comp_id"]
        .nunique()
        .reindex(all_dates, fill_value=0)
    )
    all_missing_counts = (len(all_companies) - avail_any_counts).astype(int)

    df_missing_in_estimates = pd.concat(
        [
            pd.Series(all_dates, name="date").reset_index(drop=True),
            all_missing_counts.rename("All").reset_index(drop=True),
            missing_factor_counts.reset_index(drop=True),
        ],
        axis=1,
    )

    avail_sets = obs.groupby("date")["fm_comp_id"].agg(set).to_dict()
    missing_in_all_estimates_all_dates = [
        list(set(all_companies) - avail_sets.get(d, set())) for d in all_dates
    ]

    df_missing_in_estimates.sort_values("date", ascending=True, inplace=True)
    df_missing_in_estimates.set_index("date", inplace=True)

    plt.figure()
    df_missing_in_estimates.plot()
    save_current_fig(OUTPUT_DIR, "missing_in_estimates.png")

    logger.debug(f"Stats on missing companies in estimates based factors:\n{df_missing_in_estimates.describe()}")
    overlap_missing_comp_in_all_dates = (
        set(missing_in_all_estimates_all_dates[0]).intersection(*missing_in_all_estimates_all_dates[1:])
        if missing_in_all_estimates_all_dates else set()
    )
    logger.info(f"\n\nMissing in all estimates based factors and all dates: {len(overlap_missing_comp_in_all_dates)}")
    missing_list_sizes = [len(date_list) for date_list in missing_in_all_estimates_all_dates]
    logger.info(
        f"Missing in all estimates based factors over time STATS: "
        f"[Min: {min(missing_list_sizes)}, Max: {max(missing_list_sizes)}, Mean: {np.mean(missing_list_sizes):.1f}]"
    )

    logger.debug(f"{factors_overview[factors_overview['factor_id'].isin(est_factors)][['factor_id', 'sheet_name']]}")

    # -------------------------------------------------------------------
    # Overview of companies missing in estimate based factors
    # -------------------------------------------------------------------
    total_dates = len(missing_in_all_estimates_all_dates)

    company_missing_counts = Counter()
    for date_missing_companies in missing_in_all_estimates_all_dates:
        company_missing_counts.update(date_missing_companies)

    df_company_missing_overview = pd.DataFrame([
        {
            'company': company,
            'missing_count': count,
            'total_dates': total_dates,
            'missing_percentage': (count / total_dates) * 100
        }
        for company, count in company_missing_counts.items()
    ])

    df_company_missing_overview = df_company_missing_overview.sort_values('missing_percentage', ascending=False)
    df_company_missing_overview = df_company_missing_overview.reset_index(drop=True)

    logger.info("Overview: Companies missing from ALL estimate-based factors")
    logger.info(f"Total dates analyzed: {total_dates}")
    logger.info(f"Total unique companies ever missing: {len(df_company_missing_overview)}")
    logger.debug("\nTop companies by missing percentage:\n")
    logger.debug(f"{df_company_missing_overview.head(5)}")

    comp_missing_by_decentils = df_company_missing_overview.groupby(
        pd.cut(df_company_missing_overview['missing_percentage'], bins=np.arange(0, 110, 10)), observed=False
    ).size().reset_index(name='count')
    logger.debug("\nCompanies missing by deciles of missing percentage of the dates analysed:\n")
    logger.debug(f"{comp_missing_by_decentils}")

    companies_missing_min_100_pct = df_company_missing_overview[df_company_missing_overview['missing_percentage'] >= 100]
    companies_missing_min_90_pct = df_company_missing_overview[df_company_missing_overview['missing_percentage'] >= 90]
    logger.info(f"Companies missing at least 90% of the dates analyzed: {len(companies_missing_min_90_pct)}")
    companies_missing_min_80_pct = df_company_missing_overview[df_company_missing_overview['missing_percentage'] >= 80]
    logger.info(f"Companies missing at least 80% of the dates analyzed: {len(companies_missing_min_80_pct)}")

    # -------------------------------------------------------------------
    # Comparing the est not available companies with edge case companies
    # -------------------------------------------------------------------
    logger.debug(f"Extreme companies (is_extreme == True): \n   Amount: {len(extreme_company)}")
    logger.debug(
        f"Extreme companies missing at least 100% of the dates analyzed: \n   "
        f"Amount: {len(set(extreme_company).intersection(companies_missing_min_100_pct['company']))} \n   "
        f"Set: {set(extreme_company).intersection(companies_missing_min_100_pct['company'])}"
    )
    logger.debug(
        f"Extreme companies missing at least 90% of the dates analyzed: \n   "
        f"Amount: {len(set(extreme_company).intersection(companies_missing_min_90_pct['company']))} \n   "
        f"Set: {set(extreme_company).intersection(companies_missing_min_90_pct['company'])}"
    )
    logger.debug(
        f"Extreme companies missing at least 80% of the dates analyzed: \n   "
        f"Amount: {len(set(extreme_company).intersection(companies_missing_min_80_pct['company']))} \n   "
        f"Set: {set(extreme_company).intersection(companies_missing_min_80_pct['company'])}"
    )

    logger.debug(f"Problematic companies (value.abs() == 99999999): \n   Amount: {len(problematic_comp)}")
    logger.debug(
        f"Problematic companies missing at least 100% of the dates analyzed: \n   "
        f"Amount: {len(set(problematic_comp).intersection(companies_missing_min_100_pct['company']))} \n   "
        f"Set: {set(problematic_comp).intersection(companies_missing_min_100_pct['company'])}"
    )
    logger.debug(
        f"Problematic companies missing at least 90% of the dates analyzed: \n   "
        f"Amount: {len(set(problematic_comp).intersection(companies_missing_min_90_pct['company']))} \n   "
        f"Set: {set(problematic_comp).intersection(companies_missing_min_90_pct['company'])}"
    )
    logger.debug(
        f"Problematic companies missing at least 80% of the dates analyzed: \n   "
        f"Amount: {len(set(problematic_comp).intersection(companies_missing_min_80_pct['company']))} \n   "
        f"Set: {set(problematic_comp).intersection(companies_missing_min_80_pct['company'])}"
    )

    logger.debug(f"companies NaN counts:\n{companies.isna().sum()}")
    logger.debug(f"sectors NaN counts:\n{sectors.isna().sum()}")
    logger.debug(f"countries NaN counts:\n{countries.isna().sum()}")
    logger.debug(f"factors_overview NaN counts:\n{factors_overview.isna().sum()}")
    logger.debug(f"df_all NaN counts:\n{df_all.isna().sum()}")

    # -------------------------------------------------------------------
    # Uploading the "raw" data to the database
    # -------------------------------------------------------------------
    config = load_db_config(CONFIG_PATH)
    db_conn = get_db_engine(config)
    logger.info(f"Database connection established to: {config['db_name']}")

    current_timestamp = datetime.now()

    companies_upload = companies.copy()
    sectors_upload = sectors.copy()
    countries_upload = countries.copy()
    factors_overview_upload = factors_overview.copy()

    companies_upload = companies_upload.dropna(subset=['fm_comp_id'])
    companies_upload = companies_upload[companies_upload['fm_comp_id'] != 0]
    sectors_upload = sectors_upload.dropna(subset=['icbsc'])
    countries_upload = countries_upload.dropna(subset=['country_iso2'])
    factors_overview_upload = factors_overview_upload.dropna(subset=['factor_id'])
    factors_overview_upload = factors_overview_upload[factors_overview_upload['factor_id'] != 0]

    companies_upload['update_timestamp'] = current_timestamp
    sectors_upload['update_timestamp'] = current_timestamp
    countries_upload['update_timestamp'] = current_timestamp
    factors_overview_upload['update_timestamp'] = current_timestamp

    logger.info(f"update_timestamp added: {current_timestamp}")
    logger.info("Data cleaned - removed null/zero primary keys")

    logger.info("\n" + "=" * 80)
    logger.info("UPLOADING ATTRIBUTE TABLES TO DATABASE")
    logger.info("=" * 80)

    logger.info("\n[1/4] Uploading companies table...")
    companies_upload.to_sql(
        name='fm_attr__companies',
        con=db_conn,
        index=False,
        if_exists='append',
        chunksize=4096,
        method=insert_on_duplicate,
    )
    logger.info(f"Uploaded {len(companies_upload):,} records to 'fm_attr__companies' table")

    logger.info("\n[2/4] Uploading sectors table...")
    sectors_upload.to_sql(
        name='fm_attr__sectors',
        con=db_conn,
        index=False,
        if_exists='append',
        chunksize=4096,
        method=insert_on_duplicate,
    )
    logger.info(f"Uploaded {len(sectors_upload):,} records to 'fm_attr__sectors' table")

    logger.info("\n[3/4] Uploading countries table...")
    countries_upload.to_sql(
        name='fm_attr__countries',
        con=db_conn,
        index=False,
        if_exists='append',
        chunksize=4096,
        method=insert_on_duplicate,
    )
    logger.info(f"Uploaded {len(countries_upload):,} records to 'fm_attr__countries' table")

    logger.info("\n[4/4] Uploading factors_overview table...")
    factors_overview_upload.to_sql(
        name='fm_attr__factors_overview',
        con=db_conn,
        index=False,
        if_exists='append',
        chunksize=4096,
        method=insert_on_duplicate,
    )
    logger.info(f"Uploaded {len(factors_overview_upload):,} records to 'fm_attr__factors_overview' table")

    logger.info("\nAll attribute tables uploaded successfully!")

    # -------------------------------------------------------------------
    # Upload fm_input__raw table
    # -------------------------------------------------------------------
    logger.info("\n" + "=" * 80)
    logger.info("UPLOADING FACTOR VALUES TO DATABASE")
    logger.info("=" * 80)

    logger.info("\nPreparing fm_input__raw data for upload...")

    df_all_upload = df_all.copy()

    logger.info("... Cleaning and validating data...")

    initial_count = len(df_all_upload)

    df_all_upload = df_all_upload.dropna(subset=['factor_id', 'fm_comp_id', 'date'])
    logger.info(f"Removed {initial_count - len(df_all_upload):,} rows with null primary keys")

    before_zero_removal = len(df_all_upload)
    df_all_upload = df_all_upload[df_all_upload['factor_id'] != 0]
    df_all_upload = df_all_upload[df_all_upload['fm_comp_id'] != 0]
    if before_zero_removal > len(df_all_upload):
        logger.info(f"Removed {before_zero_removal - len(df_all_upload):,} rows with zero primary keys")

    before_null_removal = len(df_all_upload)
    df_all_upload = df_all_upload.dropna(subset=['value'])
    if before_null_removal > len(df_all_upload):
        logger.info(f"Removed {before_null_removal - len(df_all_upload):,} rows with null values")

    df_all_upload['factor_id'] = df_all_upload['factor_id'].astype(int)
    df_all_upload['fm_comp_id'] = df_all_upload['fm_comp_id'].astype(int)
    df_all_upload['date'] = pd.to_datetime(df_all_upload['date'])
    df_all_upload['value'] = df_all_upload['value']

    df_all_upload['is_extreme'] = df_all_upload['is_extreme'].astype(int)

    df_all_upload['update_timestamp'] = current_timestamp

    logger.info("Data cleaning completed")
    logger.info(f"  - Initial records: {initial_count:,}")
    logger.info(f"  - Records after cleaning: {len(df_all_upload):,}")
    logger.info(f"  - Records removed: {initial_count - len(df_all_upload):,}")

    logger.info(f"\nUploading {len(df_all_upload):,} records to 'fm_input__raw' table...")
    logger.info("This may take a few minutes...")

    try:
        df_all_upload.to_sql(
            name='fm_input__raw',
            con=db_conn,
            index=False,
            if_exists='append',
            chunksize=4096,
            method=insert_on_duplicate,
        )

        logger.info(f"\nSuccessfully uploaded {len(df_all_upload):,} records to 'fm_input__raw' table")

        logger.info("\n" + "=" * 80)
        logger.info("DATABASE UPLOAD COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info("\nSummary:")
        logger.info(f"  - Companies:        {len(companies_upload):,} records")
        logger.info(f"  - Sectors:          {len(sectors_upload):,} records")
        logger.info(f"  - Countries:        {len(countries_upload):,} records")
        logger.info(f"  - Factors Overview: {len(factors_overview_upload):,} records")
        logger.info(f"  - Factor Values:    {len(df_all_upload):,} records")
        logger.info(f"\nTimestamp: {current_timestamp}")
        logger.info("\nNote: Duplicate records (based on primary keys) have been updated")
        logger.info("      with the newest values. The update_timestamp tracks the last update.")

    except Exception as e:
        logger.error(f"\nError uploading data: {str(e)}")
        logger.error("\nDebug info:")
        logger.error(f"  - DataFrame shape: {df_all_upload.shape}")
        logger.error(f"  - Columns: {list(df_all_upload.columns)}")
        logger.error(f"  - Data types:\n{df_all_upload.dtypes}")
        logger.error("\n  - First row:")
        logger.error(f"{df_all_upload.iloc[0]}")
        raise


if __name__ == "__main__":
    main()
