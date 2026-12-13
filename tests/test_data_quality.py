"""QA tests for raw schema integrity and deterministic data cleaning."""

import pandas as pd

from src.config import EXPECTED_RAW_COLUMNS, RAW_DATA_PATH
from src.data_cleaning import clean_churn_data, run_data_quality_audit, validate_raw_schema


def test_raw_schema_and_row_count() -> None:
    df = pd.read_csv(RAW_DATA_PATH)
    validate_raw_schema(df)
    assert list(df.columns) == EXPECTED_RAW_COLUMNS
    assert len(df) == 6418
    assert df["Customer_ID"].nunique() == 6418


def test_data_quality_audit_invariants() -> None:
    df = pd.read_csv(RAW_DATA_PATH)
    audit = run_data_quality_audit(df)
    assert audit["duplicate_rows"] == 0
    assert audit["duplicate_customer_ids"] == 0
    assert audit["negative_monthly_charge_count"] == 107
    assert audit["phone_no_multiline_all_null"] is True
    assert audit["internet_no_type_all_null"] is True
    assert audit["max_revenue_identity_diff"] < 1e-6


def test_cleaning_removes_unexpected_nulls_and_flags_anomalies() -> None:
    df = pd.read_csv(RAW_DATA_PATH)
    cleaned = clean_churn_data(df)

    # All categorical columns should have zero nulls after conditional imputation
    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        assert cleaned[col].isna().sum() == 0, f"Unexpected nulls in {col}"

    # Negative monthly charges preserved in flag & nulled in clean numeric column
    assert cleaned["Is_Negative_Monthly_Charge"].sum() == 107
    assert cleaned["Monthly_Charge_Clean"].dropna().min() >= 0
    assert cleaned["Monthly_Charge_Clean"].isna().sum() == 107

    # Tenure & Age segments match Power BI categories
    expected_tenure_groups = {
        "< 6 Months",
        "6-12 Months",
        "12-18 Months",
        "18-24 Months",
        ">= 24 Months",
    }
    assert set(cleaned["Tenure_Group"].unique()) == expected_tenure_groups
    assert set(cleaned["Age_Group"].unique()) == {"<20", "20-35", "35-50", ">50"}
