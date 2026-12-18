"""SHAP explainability and evaluation visualization scripts for SupplyChainIQ."""

from __future__ import annotations

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.metrics import roc_curve, roc_auc_score

from src.data.load_data import load_clean_modeling_data
from src.evaluation.metrics import threshold_sweep
from src.features.feature_config import CONSERVATIVE_FEATURES, TARGET_COLUMN
from src.models.train import chronological_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"


def generate_evaluation_plots() -> dict[str, str]:
    """Generate ROC comparison, threshold trade-off, and SHAP feature importance plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_modeling_data(save_processed=False)
    train_df, test_df = chronological_split(df, cutoff_date="2018-01-01")
    X_test = test_df[CONSERVATIVE_FEATURES]
    y_test = test_df[TARGET_COLUMN]

    model_files = {
        "Logistic Regression": MODELS_DIR / "logistic_regression_model.pkl",
        "Random Forest": MODELS_DIR / "random_forest_model.pkl",
        "XGBoost": MODELS_DIR / "xgboost_model.pkl",
    }

    # 1. ROC curve comparison
    plt.figure(figsize=(8, 6))
    for label, path in model_files.items():
        pipe = joblib.load(path)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("SupplyChainIQ — Chronological ROC Curve Comparison (Jan 2018)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = FIGURES_DIR / "roc_comparison.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()

    # 2. Threshold trade-off for best model on chronological validation (Q4 2017)
    best_pipe = joblib.load(MODELS_DIR / "best_model.pkl")
    val_train_df, val_df = chronological_split(train_df, cutoff_date="2017-10-01")
    val_pipe = clone(best_pipe)
    val_pipe.fit(val_train_df[CONSERVATIVE_FEATURES], val_train_df[TARGET_COLUMN])
    val_prob = val_pipe.predict_proba(val_df[CONSERVATIVE_FEATURES])[:, 1]
    sweep = threshold_sweep(val_df[TARGET_COLUMN], val_prob, thresholds=np.linspace(0.30, 0.70, 9))

    plt.figure(figsize=(8, 5))
    plt.plot(sweep["threshold"], sweep["precision"], marker="o", label="Precision")
    plt.plot(sweep["threshold"], sweep["recall"], marker="s", label="Recall")
    plt.plot(sweep["threshold"], sweep["f1"], marker="^", label="F1 Score")
    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("SupplyChainIQ — Precision / Recall / F1 vs. Threshold (Chronological Val Q4 2017)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    thr_path = FIGURES_DIR / "threshold_tradeoff.png"
    plt.savefig(thr_path, dpi=150)
    plt.close()

    # 3. SHAP feature importance on XGBoost (log-odds / probability contribution)
    xgb_pipe = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    pre = xgb_pipe.named_steps["preprocessing"]
    clf = xgb_pipe.named_steps["classifier"]

    X_sample = X_test.head(200)
    X_sample_num = pre.transform(X_sample).toarray()
    feature_names = pre.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_sample_num)
    if not np.isfinite(shap_vals).all():
        raise ValueError("Non-finite SHAP values encountered.")

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = (
        pd.DataFrame({"Feature": feature_names, "MeanAbsSHAP": mean_abs_shap})
        .sort_values("MeanAbsSHAP", ascending=False)
        .head(15)
        .sort_values("MeanAbsSHAP", ascending=True)
    )

    plt.figure(figsize=(10, 6))
    plt.barh(shap_df["Feature"], shap_df["MeanAbsSHAP"], color="#1f77b4")
    plt.xlabel("Mean |SHAP value| (impact on log-odds)")
    plt.title("SupplyChainIQ — Top 15 SHAP Feature Importances (XGBoost)")
    plt.tight_layout()
    shap_path = FIGURES_DIR / "shap_top_features.png"
    plt.savefig(shap_path, dpi=150)
    plt.close()

    return {
        "roc_comparison": str(roc_path),
        "threshold_tradeoff": str(thr_path),
        "shap_top_features": str(shap_path),
        "top_shap_feature": str(shap_df.iloc[-1]["Feature"]),
        "top_shap_value": float(shap_df.iloc[-1]["MeanAbsSHAP"]),
    }


if __name__ == "__main__":
    info = generate_evaluation_plots()
    print("Generated plots:", info)
