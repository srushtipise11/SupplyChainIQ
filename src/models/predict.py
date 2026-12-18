"""Inference helper for SupplyChainIQ late delivery risk prediction."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features.feature_config import CONSERVATIVE_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load a trained scikit-learn Pipeline model from disk."""
    return joblib.load(model_path)


def predict_late_delivery_risk(
    model,
    orders_df: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Return predicted class and late-delivery probability for pre-shipment orders."""
    X = orders_df[CONSERVATIVE_FEATURES].copy()
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return pd.DataFrame(
        {
            "late_delivery_probability": np.round(probs, 4),
            "predicted_late_delivery": preds,
        },
        index=orders_df.index,
    )
