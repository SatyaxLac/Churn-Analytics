"""QA tests for leak-free calibrated ML pipeline, dual-cohort scoring, and quality gates."""

import pandas as pd

from src.config import MODEL_METRICS_PATH, MODEL_PIPELINE_PATH
from src.data_cleaning import clean_churn_data
from src.predict import score_customers
from src.train_model import FEATURE_COLUMNS, train_and_evaluate


def test_pipeline_trains_and_meets_quality_gates() -> None:
    report = train_and_evaluate(save_artifacts=True)
    selected = report["selected_model"]
    test_metrics = selected["test_metrics_at_0_5"]

    assert test_metrics["roc_auc"] >= 0.85
    assert test_metrics["pr_auc"] >= 0.70
    assert test_metrics["accuracy"] >= 0.80
    assert test_metrics["brier_score"] <= 0.14

    assert report["onboarding_structural_model"]["test_metrics_at_0_5"]["roc_auc"] >= 0.80

    assert MODEL_PIPELINE_PATH.exists()
    assert MODEL_METRICS_PATH.exists()
    for leaky_col in ["Customer_ID", "Customer_Status", "Churn_Category", "Churn_Reason"]:
        assert leaky_col not in FEATURE_COLUMNS


def test_dual_cohort_scoring_handles_unseen_categories_and_new_joiners() -> None:
    if not MODEL_PIPELINE_PATH.exists():
        train_and_evaluate(save_artifacts=True)

    sample = pd.DataFrame(
        [
            {
                "Customer_ID": "TEST-MATURE-RISK",
                "Gender": "Female",
                "Age": 55,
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
            },
            {
                "Customer_ID": "TEST-JOINED-SAFE",
                "Gender": "Male",
                "Age": 38,
                "Married": "Yes",
                "State": "Karnataka",
                "Number_of_Referrals": 6,
                "Tenure_in_Months": 1,
                "Value_Deal": "Deal 1",
                "Phone_Service": "Yes",
                "Multiple_Lines": "No",
                "Internet_Service": "Yes",
                "Internet_Type": "DSL",
                "Online_Security": "Yes",
                "Online_Backup": "Yes",
                "Device_Protection_Plan": "Yes",
                "Premium_Support": "Yes",
                "Streaming_TV": "No",
                "Streaming_Movies": "No",
                "Streaming_Music": "No",
                "Unlimited_Data": "Yes",
                "Contract": "Two Year",
                "Paperless_Billing": "No",
                "Payment_Method": "Credit Card",
                "Monthly_Charge": 55.0,
                "Total_Charges": 55.0,
                "Total_Refunds": 0.0,
                "Total_Extra_Data_Charges": 0.0,
                "Total_Long_Distance_Charges": 0.0,
                "Total_Revenue": 55.0,
                "Customer_Status": "Joined",
                "Churn_Category": None,
                "Churn_Reason": None,
            },
        ]
    )
    cleaned = clean_churn_data(sample)
    scored = score_customers(cleaned).set_index("Customer_ID")

    for cid in ["TEST-MATURE-RISK", "TEST-JOINED-SAFE"]:
        prob = float(scored.loc[cid, "Churn_Probability"])
        assert 0.0 <= prob <= 1.0

    # Safe Two-Year Joined customer must not be falsely flagged as Critical due to low Total_Charges
    assert scored.loc["TEST-JOINED-SAFE", "Scoring_Model"] == "Onboarding_Structural"
    assert float(scored.loc["TEST-JOINED-SAFE", "Churn_Probability"]) < 0.30
    assert scored.loc["TEST-MATURE-RISK", "Scoring_Model"] == "Mature_Full_History"
