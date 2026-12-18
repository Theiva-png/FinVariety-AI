
import pandas as pd
import numpy as np

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "financial_statements.parquet"
)


def safe_divide(numerator, denominator):

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


def calculate_financial_metrics(df):

    df = df.copy()

    df = df.sort_values(
        ["company", "fiscal_year"]
    ).reset_index(drop=True)

    previous_revenue = df.groupby(
        "company"
    )["revenue"].shift(1)

    previous_year = df.groupby(
        "company"
    )["fiscal_year"].shift(1)

    df["revenue_growth_pct"] = (

        safe_divide(
            df["revenue"] - previous_revenue,
            previous_revenue
        ) * 100

    ).where(
        df["fiscal_year"] - previous_year == 1
    )

    df["net_profit_margin_pct"] = (

        safe_divide(
            df["net_income"],
            df["revenue"]
        ) * 100

    )

    df["operating_margin_pct"] = (

        safe_divide(
            df["operating_income"],
            df["revenue"]
        ) * 100

    )

    df["current_ratio"] = safe_divide(

        df["current_assets"],
        df["current_liabilities"]

    )

    df["liabilities_to_equity"] = safe_divide(

        df["total_liabilities"],
        df["shareholders_equity"]

    )

    return df


def load_financial_data():

    df = pd.read_parquet(DATA_PATH)

    return calculate_financial_metrics(df)


def get_company_metrics(company, year):

    df = load_financial_data()

    result = df[

        df["company"].str.casefold().eq(
            company.strip().casefold()
        )

        & df["fiscal_year"].eq(year)

    ]

    if result.empty:

        raise ValueError(
            f"No financial data for {company}, FY {year}"
        )

    return result.reset_index(drop=True)


def compare_companies(companies, year):

    if not companies:
        raise ValueError("Select at least one company")

    results = [

        get_company_metrics(company, year)

        for company in companies

    ]

    return pd.concat(
        results,
        ignore_index=True
    )
