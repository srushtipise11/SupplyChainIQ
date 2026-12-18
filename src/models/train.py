"""Training pipeline for SupplyChainIQ late delivery risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.load_data import load_clean_modeling_data
from src.evaluation.metrics import evaluate_classifier, threshold_sweep
from src.features.feature_config import (
    CONSERVATIVE_FEATURES,
    GROUP_COLUMN,
    TARGET_COLUMN,
    assert_no_leakage,
    build_preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def chronological_split(
    df: pd.DataFrame,
    cutoff_date: str = "2018-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame chronologically into train (< cutoff_date) and test (>= cutoff_date)."""
    cutoff = pd.Timestamp(cutoff_date)
    train_df = df[df["order_date"] < cutoff].copy()
    test_df = df[df["order_date"] >= cutoff].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty train or test set.")
    return train_df, test_df


def grouped_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame by Order Id so items from the same order never cross train/test."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df[TARGET_COLUMN], groups=df[GROUP_COLUMN]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def build_candidate_models() -> dict[str, Pipeline]:
    """Create leakage-safe model pipelines for comparison."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessing", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessing", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=16,
                        min_samples_leaf=10,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessing", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.08,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(save_artifacts: bool = True) -> dict:
    """Train all candidate models on chronological split, evaluate, and save artifacts."""
    df = load_clean_modeling_data(save_processed=save_artifacts)
    assert_no_leakage(CONSERVATIVE_FEATURES)

    train_df, test_df = chronological_split(df, cutoff_date="2018-01-01")
    X_train = train_df[CONSERVATIVE_FEATURES]
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df[CONSERVATIVE_FEATURES]
    y_test = test_df[TARGET_COLUMN]

    models = build_candidate_models()
    results: dict[str, dict] = {}
    best_name = ""
    best_auc = -1.0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_classifier(y_test, y_pred, y_prob)
        results[name] = metrics

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = name

        if save_artifacts:
            if name == "random_forest":
                joblib.dump(pipeline, MODELS_DIR / "random_forest_model.pkl", compress=3)
            elif name == "xgboost":
                joblib.dump(pipeline, MODELS_DIR / "xgboost_model.pkl", compress=3)
            elif name == "logistic_regression":
                joblib.dump(pipeline, MODELS_DIR / "logistic_regression_model.pkl", compress=3)

    # Tune classification threshold on a chronological validation split (Q4 2017)
    # rather than on the final Jan 2018 holdout test set.
    val_train_df, val_df = chronological_split(train_df, cutoff_date="2017-10-01")
    val_pipeline = clone(models[best_name])
    val_pipeline.fit(val_train_df[CONSERVATIVE_FEATURES], val_train_df[TARGET_COLUMN])
    val_prob = val_pipeline.predict_proba(val_df[CONSERVATIVE_FEATURES])[:, 1]
    thresholds_df = threshold_sweep(val_df[TARGET_COLUMN], val_prob)
    selected_threshold = float(thresholds_df.loc[thresholds_df["f1"].idxmax(), "threshold"])

    best_pipeline = models[best_name]
    best_prob = best_pipeline.predict_proba(X_test)[:, 1]
    best_test_at_selected_threshold = evaluate_classifier(
        y_test,
        (best_prob >= selected_threshold).astype(int),
        best_prob,
    )

    summary = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "num_features": len(CONSERVATIVE_FEATURES),
        "features": CONSERVATIVE_FEATURES,
        "best_model": best_name,
        "selected_threshold_from_val": selected_threshold,
        "metrics": results,
        "best_model_val_thresholds": thresholds_df.to_dict(orient="records"),
        "best_model_test_at_selected_threshold": best_test_at_selected_threshold,
    }

    if save_artifacts:
        joblib.dump(best_pipeline, MODELS_DIR / "best_model.pkl", compress=3)
        (MODELS_DIR / "metrics_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return summary


if __name__ == "__main__":
    output = train_and_evaluate(save_artifacts=True)
    print(json.dumps(output["metrics"], indent=2))
    print("Best model by ROC-AUC:", output["best_model"])
