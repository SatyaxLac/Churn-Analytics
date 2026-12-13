"""Centralized configuration, paths, and business constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "customer_churn_dataset.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "churn_cleaned.csv"
SQLITE_DB_PATH = PROJECT_ROOT / "data" / "processed" / "churn_analytics.db"
SQL_DIR = PROJECT_ROOT / "sql"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PIPELINE_PATH = MODELS_DIR / "churn_model_pipeline.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
KPI_SUMMARY_PATH = REPORTS_DIR / "kpi_summary.json"
SCORED_ACTIVE_CUSTOMERS_PATH = REPORTS_DIR / "active_customer_risk_scores.csv"

EXPECTED_RAW_COLUMNS = [
    "Customer_ID",
    "Gender",
    "Age",
    "Married",
    "State",
    "Number_of_Referrals",
    "Tenure_in_Months",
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
    "Monthly_Charge",
    "Total_Charges",
    "Total_Refunds",
    "Total_Extra_Data_Charges",
    "Total_Long_Distance_Charges",
    "Total_Revenue",
    "Customer_Status",
    "Churn_Category",
    "Churn_Reason",
]

INTERNET_ADDON_COLUMNS = [
    "Internet_Type",
    "Online_Security",
    "Online_Backup",
    "Device_Protection_Plan",
    "Premium_Support",
    "Streaming_TV",
    "Streaming_Movies",
    "Streaming_Music",
    "Unlimited_Data",
]

LEAKY_OR_ID_COLUMNS = [
    "Customer_ID",
    "Customer_Status",
    "Churn_Category",
    "Churn_Reason",
]

# Modeling features exclude Customer_ID, post-hoc churn labels, and exact linear
# sum column Total_Revenue (Total_Charges - Total_Refunds + Extra + LongDistance)
# when testing collinearity; wait - tree & regularized models handle or benefit from
# explicit non-redundant engineering. We keep raw behavioral/billing features and
# engineered ratios explicitly documented.
RANDOM_STATE = 42

# Retention economics assumptions (used for threshold optimization & ROI scenarios)
RETENTION_OFFER_COST = 25.0  # One-time outreach / promo cost per targeted customer ($)
RETENTION_SAVE_RATE = 0.30   # Conservative 30% save rate among targeted true churners
EXPECTED_RETAINED_MONTHS = 6 # Conservative 6-month post-save revenue horizon
