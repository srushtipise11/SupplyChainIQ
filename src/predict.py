
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"

PREDICTION_THRESHOLD = 0.40


def load_model():
    """Load the trained SupplyChainIQ model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_delivery_risk(order_data, threshold=PREDICTION_THRESHOLD):
    """Predict late-delivery risk for one or more orders."""

    if not isinstance(order_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    model = load_model()
    expected_features = list(model.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in order_data.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    order_data = order_data[expected_features].copy()

    if order_data.isnull().any().any():
        raise ValueError("Input contains missing values.")

    probabilities = model.predict_proba(order_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "Late Delivery Probability (%)": probabilities * 100,
        "Prediction": predictions,
        "Risk Status": [
            "Late Delivery Risk" if p == 1
            else "Low Delivery Risk"
            for p in predictions
        ]
    }, index=order_data.index)

    return results


if __name__ == "__main__":
    model = load_model()
    print("SupplyChainIQ model loaded successfully!")
    print("Expected features:", model.n_features_in_)
    print("Prediction threshold:", PREDICTION_THRESHOLD)
