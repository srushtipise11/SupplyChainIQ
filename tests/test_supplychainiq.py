"""Automated tests for SupplyChainIQ leakage prevention, splits, and inference."""

from __future__ import annotations

import unittest
from pathlib import Path
import pandas as pd

from src.data.load_data import load_clean_modeling_data
from src.features.feature_config import (
    CONSERVATIVE_CATEGORICAL_FEATURES,
    CONSERVATIVE_FEATURES,
    CONSERVATIVE_NUMERICAL_FEATURES,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    assert_no_leakage,
)
from src.models.predict import load_model, predict_late_delivery_risk
from src.models.train import chronological_split, grouped_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestSupplyChainIQ(unittest.TestCase):
    def test_conservative_feature_counts_and_leakage_guard(self) -> None:
        self.assertEqual(len(CONSERVATIVE_CATEGORICAL_FEATURES), 10)
        self.assertEqual(len(CONSERVATIVE_NUMERICAL_FEATURES), 12)
        self.assertEqual(len(CONSERVATIVE_FEATURES), 22)
        assert_no_leakage(CONSERVATIVE_FEATURES)

        for leaky_col in LEAKAGE_COLUMNS + ["Order Id", TARGET_COLUMN]:
            with self.assertRaises(ValueError):
                assert_no_leakage(CONSERVATIVE_FEATURES + [leaky_col])

    def test_clean_modeling_data_and_splits(self) -> None:
        df = load_clean_modeling_data(save_processed=False)
        self.assertEqual(len(df), 180519)
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, df.columns)

        train_df, test_df = chronological_split(df, cutoff_date="2018-01-01")
        self.assertEqual(len(train_df), 178396)
        self.assertEqual(len(test_df), 2123)
        self.assertTrue((train_df["order_date"] < pd.Timestamp("2018-01-01")).all())
        self.assertTrue((test_df["order_date"] >= pd.Timestamp("2018-01-01")).all())

        g_train, g_test = grouped_split(df, test_size=0.2, random_state=42)
        overlap = set(g_train["Order Id"]).intersection(set(g_test["Order Id"]))
        self.assertEqual(len(overlap), 0)

    def test_saved_model_inference(self) -> None:
        model_path = PROJECT_ROOT / "models" / "best_model.pkl"
        self.assertTrue(model_path.exists(), "models/best_model.pkl must exist")
        model = load_model(model_path)

        df = load_clean_modeling_data(save_processed=False)
        sample = df.head(10)
        preds = predict_late_delivery_risk(model, sample, threshold=0.50)

        self.assertEqual(len(preds), 10)
        self.assertTrue(((preds["late_delivery_probability"] >= 0.0) & (preds["late_delivery_probability"] <= 1.0)).all())
        self.assertTrue(preds["predicted_late_delivery"].isin([0, 1]).all())


if __name__ == "__main__":
    unittest.main()
