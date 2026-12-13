"""QA tests for leak-free ML pipeline, inference bounds, and quality gates."""

import joblib
import pandas as pd

from src.config import MODEL_METRICS_PATH, MODEL_PIPELINE_PATH
from src.data_cleaning import clean_churn_data
from src.predict import score_customers
from src.train_model import FEATURE_COLUMNS, train_and_evaluate


def test_pipeline_trains_and_meets_quality_gates() -> None:
    report = train_and_evaluate(save_artifacts=True)
    selected = report["selected_model"]
    test_metrics = selected["test_metrics_at_0_5"]

    # Minimum quality gates on held-out test set
    assert test_metrics["roc_auc"] >= 0.85
    assert test_metrics["pr_auc"] >= 0.70
    assert test_metrics["accuracy"] >= 0.80

    # Ensure pipeline artifact exists and excludes leaky post-hoc columns
    assert MODEL_PIPELINE_PATH.exists()
    assert MODEL_METRICS_PATH.exists()
    for leaky_col in ["Customer_ID", "Customer_Status", "Churn_Category", "Churn_Reason"]:
        assert leaky_col not in FEATURE_COLUMNS


def test_scoring_handles_unseen_categories_and_returns_valid_probabilities() -> None:
    if not MODEL_PIPELINE_PATH.exists():
        train_and_evaluate(save_artifacts=True)

    sample = pd.DataFrame(
        [
            {
                "Customer_ID": "TEST-001",
                "Gender": "Female",
                "Age": 42,
                "Married": "No",
                "State": "Unknown_Future_State",
                "Number_of_Referrals": 0,
                "Tenure_in_Months": 4,
                "Value_Deal": "Deal 5",
                "Phone_Service": "Yes",
                "Multiple_Lines": "No",
                "Internet_Service": "Yes",
                "Internet_Type": "Fiber Optic",
                "Online_Security": "No",
                "Online_Backup": "No",
                "Device_Protection_Plan": "No",
                "Premium_Support": "No",
                "Streaming_TV": "Yes",
                "Streaming_Movies": "Yes",
                "Streaming_Music": "No",
                "Unlimited_Data": "Yes",
                "Contract": "Month-to-Month",
                "Paperless_Billing": "Yes",
                "Payment_Method": "Mailed Check",
                "Monthly_Charge": 95.0,
                "Total_Charges": 380.0,
                "Total_Refunds": 0.0,
                "Total_Extra_Data_Charges": 0.0,
                "Total_Long_Distance_Charges": 50.0,
                "Total_Revenue": 430.0,
                "Customer_Status": "Stayed",
                "Churn_Category": None,
                "Churn_Reason": None,
            }
        ]
    )
    cleaned = clean_churn_data(sample)
    scored = score_customers(cleaned)
    assert len(scored) == 1
    prob = float(scored.loc[0, "Churn_Probability"])
    assert 0.0 <= prob <= 1.0
    assert scored.loc[0, "Risk_Tier"] in {
        "Critical (>=70%)",
        "High (50-69%)",
        "Medium (30-49%)",
        "Low (<30%)",
    }
