"""Leak-free ML training, CV benchmarking, probability calibration, and ROI tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    EXPECTED_RETAINED_MONTHS,
    FIGURES_DIR,
    MODEL_METRICS_PATH,
    MODEL_PIPELINE_PATH,
    RANDOM_STATE,
    RETENTION_OFFER_COST,
    RETENTION_SAVE_RATE,
    display_path,
)
from src.data_cleaning import load_and_clean

sns.set_theme(style="whitegrid")

CUMULATIVE_BILLING_FEATURES = [
    "Total_Charges",
    "Total_Refunds",
    "Total_Extra_Data_Charges",
    "Total_Long_Distance_Charges",
]

NUMERIC_FEATURES = [
    "Age",
    "Number_of_Referrals",
    "Tenure_in_Months",
    "Monthly_Charge_Clean",
    "Total_Charges",
    "Total_Refunds",
    "Total_Extra_Data_Charges",
    "Total_Long_Distance_Charges",
    "Is_Negative_Monthly_Charge",
    "Active_Addon_Count",
    "Protection_Addon_Count",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "State",
    "Value_Deal",
    "Phone_Service",
    "Multiple_Lines",
    "Internet_Service",
    "Internet_Type",
    "Online_Security",
    "Online_Backup",
    "Device_Protection_Plan",
    "Premium_Support",
    "Streaming_TV",
    "Streaming_Movies",
    "Streaming_Music",
    "Unlimited_Data",
    "Contract",
    "Paperless_Billing",
    "Payment_Method",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Structural/plan features exclude cumulative lifetime billing totals so newly
# onboarded 'Joined' accounts are not misclassified due to low cumulative spend.
STRUCTURAL_NUMERIC_FEATURES = [
    c for c in NUMERIC_FEATURES if c not in CUMULATIVE_BILLING_FEATURES
]
STRUCTURAL_FEATURE_COLUMNS = STRUCTURAL_NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def get_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Return candidate estimators for benchmarking."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def compute_net_retention_value(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly_charges: np.ndarray,
    threshold: float,
    offer_cost: float = RETENTION_OFFER_COST,
    save_rate: float = RETENTION_SAVE_RATE,
    retained_months: int = EXPECTED_RETAINED_MONTHS,
) -> float:
    """Estimate expected net dollar value ($) of targeting customers >= threshold."""
    targeted = y_prob >= threshold
    charges = np.nan_to_num(monthly_charges, nan=float(np.nanmedian(monthly_charges)))
    saved_value = (
        targeted & (y_true == 1)
    ).astype(float) * (save_rate * charges * retained_months)
    offer_spend = targeted.astype(float) * offer_cost
    return float((saved_value - offer_spend).sum())


def find_optimal_roi_threshold(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    monthly_charges: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    """Sweep probability thresholds on OOF CV predictions to maximize net retention value."""
    thresholds = np.round(np.arange(0.15, 0.86, 0.05), 2)
    curve = []
    for thr in thresholds:
        net_val = compute_net_retention_value(y_true, oof_probs, monthly_charges, float(thr))
        targeted_pct = float((oof_probs >= thr).mean() * 100)
        curve.append(
            {
                "threshold": float(thr),
                "net_value_usd": round(net_val, 2),
                "targeted_pct": round(targeted_pct, 2),
            }
        )
    best = max(curve, key=lambda r: r["net_value_usd"])
    return float(best["threshold"]), curve


def compute_roi_sensitivity_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly_charges: np.ndarray,
    threshold: float,
) -> list[dict[str, float]]:
    """Evaluate net retention value across conservative-to-optimistic ROI assumptions."""
    rows = []
    for offer_cost in [15.0, 25.0, 40.0]:
        for save_rate in [0.15, 0.25, 0.30, 0.40]:
            net_val = compute_net_retention_value(
                y_true,
                y_prob,
                monthly_charges,
                threshold,
                offer_cost=offer_cost,
                save_rate=save_rate,
            )
            rows.append(
                {
                    "offer_cost_usd": offer_cost,
                    "assumed_save_rate": save_rate,
                    "net_value_usd": round(net_val, 2),
                }
            )
    return rows


def evaluate_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute comprehensive binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def generate_model_figures(
    cv_df: pd.DataFrame,
    best_name: str,
    y_test: pd.Series,
    test_probs_by_model: dict[str, np.ndarray],
    calibrated_probs: np.ndarray,
    optimal_threshold: float,
    roi_curve: list[dict[str, float]],
    perm_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Save benchmark, ROC/PR, confusion matrix/ROI, and permutation importance plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 5. Model CV Comparison
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(cv_df))
    w = 0.25
    ax.bar(x - w, cv_df["cv_roc_auc_mean"], width=w, label="ROC-AUC", color="#1D4ED8")
    ax.bar(x, cv_df["cv_pr_auc_mean"], width=w, label="PR-AUC", color="#0EA5E9")
    ax.bar(x + w, cv_df["cv_f1_mean"], width=w, label="F1 Score", color="#10B981")
    for idx, row in cv_df.iterrows():
        ax.text(idx - w, row["cv_roc_auc_mean"] + 0.01, f"{row['cv_roc_auc_mean']:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(idx, row["cv_pr_auc_mean"] + 0.01, f"{row['cv_pr_auc_mean']:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(idx + w, row["cv_f1_mean"] + 0.01, f"{row['cv_f1_mean']:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cv_df["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("5-Fold Stratified CV Score")
    ax.set_title("Model Benchmark Comparison (5-Fold Stratified CV on Training Set)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "05_model_comparison.png", dpi=200)
    plt.close(fig)

    # 6. ROC & Precision-Recall Curves on Held-out Test Set
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probs in test_probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        lw = 2.5 if name == best_name else 1.5
        axes[0].plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, linewidth=lw, label=f"{name} (AP = {pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Test Set ROC Curves", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)

    baseline_pos = float(y_test.mean())
    axes[1].axhline(baseline_pos, color="k", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_pos:.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Test Set Precision-Recall Curves", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "06_roc_and_pr_curves.png", dpi=200)
    plt.close(fig)

    # 7. Confusion Matrix (Calibrated Best Model @ ROI Threshold) & ROI Curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    best_preds = (calibrated_probs >= optimal_threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test, best_preds, display_labels=["Stayed", "Churned"], cmap="Blues", ax=axes[0]
    )
    axes[0].set_title(f"Calibrated {best_name} Confusion Matrix (Thr = {optimal_threshold:.2f})", fontweight="bold")

    roi_df = pd.DataFrame(roi_curve)
    axes[1].plot(roi_df["threshold"], roi_df["net_value_usd"] / 1000.0, marker="o", color="#16A34A", linewidth=2)
    axes[1].axvline(optimal_threshold, color="#DC2626", linestyle="--", label=f"Optimal Thr = {optimal_threshold:.2f}")
    axes[1].set_xlabel("Calibrated Churn Probability Threshold")
    axes[1].set_ylabel("Expected Net Retention Value ($K, 6M Horizon)")
    axes[1].set_title("Business ROI Curve Across Probability Thresholds (OOF CV)", fontweight="bold")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "07_confusion_matrix_and_threshold_roi.png", dpi=200)
    plt.close(fig)

    # 8. Permutation Feature Importance (Top 12)
    top_perm = perm_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"], color="#2563EB", alpha=0.9)
    ax.set_xlabel("Mean Decrease in ROC-AUC (Permutation Importance on Test Set)")
    ax.set_title(f"Top 12 Predictive Features — Calibrated {best_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "08_permutation_feature_importance.png", dpi=200)
    plt.close(fig)


def _benchmark_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scale_pos_weight: float,
    cv: StratifiedKFold,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Run 5-fold Stratified CV across candidate estimators and collect test metrics."""
    cv_rows = []
    test_probs_by_model: dict[str, np.ndarray] = {}
    test_metrics_by_model: dict[str, Any] = {}

    for name, estimator in get_candidate_models(scale_pos_weight).items():
        pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("classifier", estimator)]
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
            n_jobs=-1,
        )
        cv_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
                "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
                "cv_pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
                "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
            }
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_probs_by_model[name] = probs
        test_metrics_by_model[name] = evaluate_binary_metrics(
            y_test.to_numpy(), probs, threshold=0.5
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    return cv_df, test_probs_by_model, test_metrics_by_model


def _fit_calibrated_pipeline(
    model_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    cv: StratifiedKFold | int,
) -> CalibratedClassifierCV:
    """Wrap a preprocessing + classifier pipeline in sigmoid probability calibration."""
    base_pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols),
            ),
            ("classifier", get_candidate_models(scale_pos_weight)[model_name]),
        ]
    )
    calibrated = CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated


def _compute_permutation_importances(
    estimator: CalibratedClassifierCV,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Compute test-set permutation importance grouped by raw input feature."""
    perm = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance_mean": np.round(perm.importances_mean, 5),
                "importance_std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate(save_artifacts: bool = True) -> dict[str, Any]:
    """Run leak-free CV benchmarking, probability calibration, onboarding model, and save artifacts."""
    df, _ = load_and_clean(save_outputs=save_artifacts)
    mature = df[df["Customer_Status"].isin(["Stayed", "Churned"])].copy()
    mature["Churn"] = (mature["Customer_Status"] == "Churned").astype(int)

    X = mature[FEATURE_COLUMNS].copy()
    y = mature["Churn"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(1, pos_count)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_df, test_probs_by_model, test_metrics_by_model = _benchmark_candidate_models(
        X_train, y_train, X_test, y_test, scale_pos_weight, cv
    )
    best_name = str(cv_df.loc[0, "model"])

    # Calibrate probabilities to true base churn risk (~28.8%) via 5-fold sigmoid CV
    calibrated_best = _fit_calibrated_pipeline(
        best_name, NUMERIC_FEATURES, CATEGORICAL_FEATURES, X_train, y_train, scale_pos_weight, cv
    )
    oof_calibrator = CalibratedClassifierCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", get_candidate_models(scale_pos_weight)[best_name]),
            ]
        ),
        method="sigmoid",
        cv=3,
    )
    calibrated_oof_probs = cross_val_predict(
        oof_calibrator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    optimal_threshold, roi_curve = find_optimal_roi_threshold(
        y_train.to_numpy(), calibrated_oof_probs, X_train["Monthly_Charge_Clean"].to_numpy()
    )

    calibrated_test_probs = calibrated_best.predict_proba(X_test)[:, 1]
    calibrated_train_probs = calibrated_best.predict_proba(X_train)[:, 1]
    train_acc_default = round(float(accuracy_score(y_train, (calibrated_train_probs >= 0.5).astype(int))), 4)

    test_metrics_default = evaluate_binary_metrics(y_test.to_numpy(), calibrated_test_probs, threshold=0.5)
    test_metrics_roi_thr = evaluate_binary_metrics(y_test.to_numpy(), calibrated_test_probs, threshold=optimal_threshold)

    test_charges = X_test["Monthly_Charge_Clean"].to_numpy()
    expected_test_net_value_default = round(
        compute_net_retention_value(y_test.to_numpy(), calibrated_test_probs, test_charges, 0.5), 2
    )
    expected_test_net_value_roi = round(
        compute_net_retention_value(y_test.to_numpy(), calibrated_test_probs, test_charges, optimal_threshold), 2
    )
    sensitivity_matrix = compute_roi_sensitivity_matrix(
        y_test.to_numpy(), calibrated_test_probs, test_charges, optimal_threshold
    )

    # Companion structural model excludes cumulative billing totals for fair 'Joined' scoring
    onboarding_calibrated = _fit_calibrated_pipeline(
        best_name,
        STRUCTURAL_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        X_train[STRUCTURAL_FEATURE_COLUMNS],
        y_train,
        scale_pos_weight,
        cv,
    )
    onboarding_test_probs = onboarding_calibrated.predict_proba(X_test[STRUCTURAL_FEATURE_COLUMNS])[:, 1]
    onboarding_test_metrics = evaluate_binary_metrics(y_test.to_numpy(), onboarding_test_probs, threshold=0.5)
    perm_df = _compute_permutation_importances(calibrated_best, X_test, y_test)

    report = {
        "dataset_split": {
            "mature_samples": int(len(mature)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_churn_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
            "feature_count_raw": len(FEATURE_COLUMNS),
            "structural_feature_count": len(STRUCTURAL_FEATURE_COLUMNS),
        },
        "cv_benchmark_uncalibrated": cv_df.to_dict(orient="records"),
        "test_metrics_uncalibrated_at_0_5": test_metrics_by_model,
        "selected_model": {
            "name": f"Calibrated {best_name} (Sigmoid CV)",
            "train_accuracy_at_0_5": train_acc_default,
            "test_metrics_at_0_5": test_metrics_default,
            "roi_optimal_threshold": optimal_threshold,
            "test_metrics_at_roi_threshold": test_metrics_roi_thr,
            "test_expected_net_retention_value_at_0_5_usd": expected_test_net_value_default,
            "test_expected_net_retention_value_at_roi_thr_usd": expected_test_net_value_roi,
            "roi_sensitivity_matrix_at_optimal_thr": sensitivity_matrix,
            "retention_economics_assumptions": {
                "offer_cost_usd": RETENTION_OFFER_COST,
                "assumed_save_rate": RETENTION_SAVE_RATE,
                "retained_horizon_months": EXPECTED_RETAINED_MONTHS,
            },
        },
        "onboarding_structural_model": {
            "purpose": "Scores newly joined accounts without cumulative billing bias (excludes Total_Charges, Total_Refunds, Extra_Data, Long_Distance)",
            "test_metrics_at_0_5": onboarding_test_metrics,
        },
        "top_15_permutation_features": perm_df.head(15).to_dict(orient="records"),
    }

    if save_artifacts:
        MODEL_PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": calibrated_best,
                "onboarding_pipeline": onboarding_calibrated,
                "model_name": f"Calibrated {best_name}",
                "feature_columns": FEATURE_COLUMNS,
                "structural_feature_columns": STRUCTURAL_FEATURE_COLUMNS,
                "optimal_threshold": optimal_threshold,
            },
            MODEL_PIPELINE_PATH,
        )
        MODEL_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        generate_model_figures(
            cv_df=cv_df,
            best_name=best_name,
            y_test=y_test,
            test_probs_by_model=test_probs_by_model,
            calibrated_probs=calibrated_test_probs,
            optimal_threshold=optimal_threshold,
            roi_curve=roi_curve,
            perm_df=perm_df,
        )

    return report


def main() -> None:
    """Train candidate models, calibrate winning pipeline, and save evaluation report."""
    report = train_and_evaluate(save_artifacts=True)
    print("5-Fold Stratified CV Benchmark (Uncalibrated Base):")
    print(pd.DataFrame(report["cv_benchmark_uncalibrated"]).to_string(index=False))
    print("\nSelected Calibrated Model Summary:")
    print(json.dumps(report["selected_model"], indent=2))
    print("\nOnboarding Structural Model (No Cumulative Billing):")
    print(json.dumps(report["onboarding_structural_model"], indent=2))
    print(f"\nSaved dual-cohort pipeline bundle to: {display_path(MODEL_PIPELINE_PATH)}")
    print(f"Saved metrics to: {display_path(MODEL_METRICS_PATH)}")


if __name__ == "__main__":
    main()
