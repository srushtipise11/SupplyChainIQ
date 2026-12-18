"""Data loading and leakage-safe preprocessing utilities for SupplyChainIQ."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.features.feature_config import (
    CONSERVATIVE_FEATURES,
    GROUP_COLUMN,
    TARGET_COLUMN,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"
CANDIDATE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "supplychain_candidate_dataset.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "supplychain_modeling_dataset.csv"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw DataCo Supply Chain dataset."""
    return pd.read_csv(path, encoding="latin1")


def prepare_modeling_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer order-date features and return a leakage-free modeling DataFrame."""
    work = df.copy()
    if "order date (DateOrders)" in work.columns:
        order_dt = pd.to_datetime(work["order date (DateOrders)"], errors="coerce")
        if order_dt.isna().any():
            raise ValueError("Found unparseable order dates in 'order date (DateOrders)'.")
        work["order_year"] = order_dt.dt.year
        work["order_month"] = order_dt.dt.month
        work["order_day"] = order_dt.dt.day
        work["order_dayofweek"] = order_dt.dt.day_of_week
        work["order_quarter"] = order_dt.dt.quarter
        work["order_date"] = order_dt.dt.normalize()
    elif {"order_year", "order_month", "order_day"}.issubset(work.columns):
        work["order_date"] = pd.to_datetime(
            {
                "year": work["order_year"],
                "month": work["order_month"],
                "day": work["order_day"],
            }
        )
    else:
        raise KeyError("Dataset must contain 'order date (DateOrders)' or year/month/day columns.")

    keep_cols = CONSERVATIVE_FEATURES + [TARGET_COLUMN, GROUP_COLUMN, "order_date"]
    return work[keep_cols].copy()


def load_clean_modeling_data(
    raw_path: Path = RAW_DATA_PATH,
    save_processed: bool = False,
) -> pd.DataFrame:
    """Load raw data and return the clean, leakage-free modeling DataFrame."""
    raw_df = load_raw_data(raw_path)
    clean_df = prepare_modeling_dataframe(raw_df)
    if save_processed:
        CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean_df.drop(columns=["order_date"]).to_csv(CLEAN_DATA_PATH, index=False)
    return clean_df
