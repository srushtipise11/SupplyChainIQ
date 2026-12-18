"""Feature definitions and leakage-prevention guards for SupplyChainIQ."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "Late_delivery_risk"
GROUP_COLUMN = "Order Id"

# Columns that reveal post-order or post-shipment outcomes (STRICTLY FORBIDDEN in X)
LEAKAGE_COLUMNS = [
    "Delivery Status",
    "Days for shipping (real)",
    "shipping date (DateOrders)",
    "Order Status",
    "calculated_delay",
]

# Identifier / PII / constant / redundant columns excluded from predictive features
IDENTIFIER_AND_REDUNDANT_COLUMNS = [
    "Order Id",
    "Order Customer Id",
    "Customer Id",
    "Order Item Id",
    "Product Card Id",
    "Order Item Cardprod Id",
    "Category Id",
    "Product Category Id",
    "Department Id",
    "Customer Email",
    "Customer Password",
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
    "Customer Zipcode",
    "Order Zipcode",
    "Product Description",
    "Product Image",
    "Product Status",
    "Order Profit Per Order",
    "Order Item Total",
    "Product Price",
    "Sales per customer",
    "Customer City",
    "Customer State",
    "Order City",
    "Order State",
    "Days for shipment (scheduled)",  # 1-to-1 with Shipping Mode
    "order date (DateOrders)",
    "order_date",
]

# Financial columns whose pre-shipment availability is uncertain
UNCERTAIN_FINANCIAL_COLUMNS = [
    "Benefit per order",
    "Order Item Profit Ratio",
]

CONSERVATIVE_CATEGORICAL_FEATURES = [
    "Type",
    "Category Name",
    "Customer Country",
    "Customer Segment",
    "Department Name",
    "Market",
    "Order Country",
    "Order Region",
    "Product Name",
    "Shipping Mode",
]

CONSERVATIVE_NUMERICAL_FEATURES = [
    "Latitude",
    "Longitude",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Quantity",
    "Sales",
    "order_year",
    "order_month",
    "order_day",
    "order_dayofweek",
    "order_quarter",
]

CONSERVATIVE_FEATURES = (
    CONSERVATIVE_CATEGORICAL_FEATURES + CONSERVATIVE_NUMERICAL_FEATURES
)


def assert_no_leakage(feature_columns: list[str]) -> None:
    """Raise ValueError if any forbidden leakage or identifier column is present."""
    forbidden = set(LEAKAGE_COLUMNS) | set(IDENTIFIER_AND_REDUNDANT_COLUMNS) | {TARGET_COLUMN}
    found = sorted(forbidden.intersection(feature_columns))
    if found:
        raise ValueError(f"Data leakage / forbidden columns detected in features: {found}")


def get_feature_target_split(
    df: pd.DataFrame,
    include_financial: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-safe feature matrix X and target y."""
    cols = list(CONSERVATIVE_FEATURES)
    if include_financial:
        cols = cols + UNCERTAIN_FINANCIAL_COLUMNS
    assert_no_leakage(cols)
    X = df[cols].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor(
    categorical_cols: list[str] | None = None,
    numerical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for categorical and numerical features."""
    cat_cols = categorical_cols if categorical_cols is not None else CONSERVATIVE_CATEGORICAL_FEATURES
    num_cols = numerical_cols if numerical_cols is not None else CONSERVATIVE_NUMERICAL_FEATURES
    assert_no_leakage(list(cat_cols) + list(num_cols))
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("numerical", StandardScaler(), num_cols),
        ]
    )
