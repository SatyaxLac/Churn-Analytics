"""Dual-cohort batch scoring utility for active customers (Stayed + Joined)."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_RETAINED_MONTHS,
    MODEL_PIPELINE_PATH,
    SCORED_ACTIVE_CUSTOMERS_PATH,
    display_path,
)
from src.data_cleaning import load_and_clean


def assign_risk_tier(prob: float) -> str:
    """Map calibrated churn probability to an actionable BA risk tier."""
    if prob >= 0.70:
        return "Critical (>=70%)"
    if prob >= 0.50:
        return "High (50-69%)"
    if prob >= 0.30:
        return "Medium (30-49%)"
    return "Low (<30%)"


def score_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Score active customers using cohort-appropriate calibrated pipelines.

    - 'Stayed' (mature accounts) are scored using the full-history calibrated pipeline.
    - 'Joined' (newly onboarded accounts) are scored using the structural/plan-based
      calibrated pipeline (excluding cumulative billing columns) so low cumulative
      Total_Charges does not trigger false critical churn alerts.
    """
    if not MODEL_PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at {MODEL_PIPELINE_PATH}. Run `python -m src.train_model` first."
        )

    bundle = joblib.load(MODEL_PIPELINE_PATH)
    mature_pipeline = bundle["pipeline"]
    onboarding_pipeline = bundle["onboarding_pipeline"]
    feature_cols = bundle["feature_columns"]
    structural_cols = bundle["structural_feature_columns"]
    optimal_threshold = float(bundle["optimal_threshold"])

    probs = np.zeros(len(df), dtype=float)
    scoring_model = np.empty(len(df), dtype=object)

    joined_mask = (df["Customer_Status"] == "Joined").to_numpy()
    mature_mask = ~joined_mask

    if mature_mask.any():
        probs[mature_mask] = mature_pipeline.predict_proba(
            df.loc[mature_mask, feature_cols]
        )[:, 1]
        scoring_model[mature_mask] = "Mature_Full_History"

    if joined_mask.any():
        probs[joined_mask] = onboarding_pipeline.predict_proba(
            df.loc[joined_mask, structural_cols]
        )[:, 1]
        scoring_model[joined_mask] = "Onboarding_Structural"

    scored = df[
        [
            "Customer_ID",
            "Customer_Status",
            "State",
            "Age",
            "Tenure_in_Months",
            "Contract",
            "Internet_Type",
            "Online_Security",
            "Premium_Support",
            "Payment_Method",
            "Monthly_Charge_Clean",
        ]
    ].copy()
    scored["Scoring_Model"] = scoring_model
    scored["Churn_Probability"] = probs.round(4)
    scored["Risk_Tier"] = [assign_risk_tier(p) for p in probs]
    scored["Flagged_For_Retention"] = (probs >= optimal_threshold).astype(int)
    scored["Expected_6M_Revenue_At_Risk"] = (
        scored["Monthly_Charge_Clean"].fillna(0)
        * EXPECTED_RETAINED_MONTHS
        * scored["Churn_Probability"]
    ).round(2)
    return scored.sort_values("Churn_Probability", ascending=False).reset_index(drop=True)


def main() -> None:
    """Score all currently active customers (Stayed + Joined) and save watchlist CSV."""
    df, _ = load_and_clean(save_outputs=True)
    active = df[df["Customer_Status"].isin(["Stayed", "Joined"])].copy()
    scored = score_customers(active)

    SCORED_ACTIVE_CUSTOMERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(SCORED_ACTIVE_CUSTOMERS_PATH, index=False)

    print("Scored Churn Probability Summary by Customer_Status:")
    print(scored.groupby("Customer_Status")["Churn_Probability"].describe().round(4).to_string())

    tier_summary = (
        scored.groupby(["Customer_Status", "Risk_Tier"])
        .agg(
            customers=("Customer_ID", "count"),
            monthly_revenue=("Monthly_Charge_Clean", "sum"),
            expected_6m_rev_at_risk=("Expected_6M_Revenue_At_Risk", "sum"),
        )
        .round(2)
    )
    print("\nActive Customer Risk Tier Summary (Stayed + Joined, n=4,686):")
    print(tier_summary.to_string())
    print(f"\nSaved scored watchlist to: {display_path(SCORED_ACTIVE_CUSTOMERS_PATH)}")


if __name__ == "__main__":
    main()
