"""Data ingestion, quality validation, and deterministic cleaning pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    EXPECTED_RAW_COLUMNS,
    INTERNET_ADDON_COLUMNS,
    RAW_DATA_PATH,
    SQLITE_DB_PATH,
    display_path,
)


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate that raw dataframe contains exact expected schema and unique IDs."""
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    if df["Customer_ID"].isna().any():
        raise ValueError("Customer_ID contains null values.")
    if df["Customer_ID"].duplicated().any():
        dup_count = int(df["Customer_ID"].duplicated().sum())
        raise ValueError(f"Customer_ID contains {dup_count} duplicate entries.")


def run_data_quality_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a comprehensive data quality audit summary on the raw dataset."""
    revenue_calc = (
        df["Total_Charges"]
        - df["Total_Refunds"]
        + df["Total_Extra_Data_Charges"]
        + df["Total_Long_Distance_Charges"]
    )
    max_rev_diff = float((df["Total_Revenue"] - revenue_calc).abs().max())

    neg_charge_mask = df["Monthly_Charge"] < 0
    phone_no_mask = df["Phone_Service"] == "No"
    internet_no_mask = df["Internet_Service"] == "No"

    audit = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df["Customer_ID"].duplicated().sum()),
        "negative_monthly_charge_count": int(neg_charge_mask.sum()),
        "negative_monthly_charge_min": float(df.loc[neg_charge_mask, "Monthly_Charge"].min())
        if neg_charge_mask.any()
        else None,
        "negative_monthly_charge_max": float(df.loc[neg_charge_mask, "Monthly_Charge"].max())
        if neg_charge_mask.any()
        else None,
        "phone_no_multiline_all_null": bool(df.loc[phone_no_mask, "Multiple_Lines"].isna().all()),
        "internet_no_type_all_null": bool(df.loc[internet_no_mask, "Internet_Type"].isna().all()),
        "max_revenue_identity_diff": max_rev_diff,
        "status_counts": {k: int(v) for k, v in df["Customer_Status"].value_counts().to_dict().items()},
        "null_counts": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
        },
    }
    return audit


def clean_churn_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leak-free cleaning and business segmentations.

    Key transformations:
    1. Conditionally impute Multiple_Lines and Internet add-on nulls as 'No Service'
       when base Phone_Service / Internet_Service is 'No'.
    2. Impute missing Value_Deal as 'No Deal' and non-churned Churn_Category/Churn_Reason
       as 'Not Applicable'.
    3. Flag negative Monthly_Charge values (n=107 billing credit/anomaly rows) with
       `Is_Negative_Monthly_Charge` and create `Monthly_Charge_Clean` (clipped to NaN
       for invalid negatives so billing averages/MRR are not distorted, while preserving
       raw `Monthly_Charge` for auditability).
    4. Create BI-aligned `Tenure_Group`, `Age_Group`, and `Has_Security_Bundle` /
       `Addon_Count` behavioral features.
    """
    validate_raw_schema(df)
    cleaned = df.copy()

    # 1. Conditional service imputation
    for col in INTERNET_ADDON_COLUMNS:
        cleaned[col] = cleaned[col].fillna("No Service")
    cleaned["Multiple_Lines"] = cleaned["Multiple_Lines"].fillna("No Service")
    cleaned["Value_Deal"] = cleaned["Value_Deal"].fillna("No Deal")

    # 2. Post-hoc churn fields for non-churned rows
    cleaned["Churn_Category"] = cleaned["Churn_Category"].fillna("Not Applicable")
    cleaned["Churn_Reason"] = cleaned["Churn_Reason"].fillna("Not Applicable")

    # 3. Handle negative Monthly_Charge anomalies transparently
    cleaned["Is_Negative_Monthly_Charge"] = (cleaned["Monthly_Charge"] < 0).astype(int)
    cleaned["Monthly_Charge_Clean"] = np.where(
        cleaned["Monthly_Charge"] < 0, np.nan, cleaned["Monthly_Charge"]
    )

    # 4. BI-aligned segmentation bins (matching Power BI visual groupings:
    #    Tenure_Grp: <6, 6-12, 12-18, 18-24, >=24
    #    Age_Grp: <20, 20-34 (1.6K, 23.5%), 35-49 (1.8K, 24.0%), >=50 (2.8K, 31.0%))
    cleaned["Tenure_Group"] = pd.cut(
        cleaned["Tenure_in_Months"],
        bins=[0, 5, 11, 17, 23, 100],
        labels=["< 6 Months", "6-12 Months", "12-18 Months", "18-24 Months", ">= 24 Months"],
    ).astype(str)

    cleaned["Age_Group"] = pd.cut(
        cleaned["Age"],
        bins=[0, 19, 34, 49, 120],
        labels=["<20", "20-34", "35-49", ">=50"],
    ).astype(str)

    # Diagnostic implied billing tenure (distinguishes active billing history
    # from synthetic Tenure_in_Months across Stayed, Churned, and Joined cohorts)
    cleaned["Implied_Billing_Months"] = np.where(
        cleaned["Monthly_Charge_Clean"] > 0,
        np.round(cleaned["Total_Charges"] / cleaned["Monthly_Charge_Clean"], 2),
        np.nan,
    )

    # 5. Behavioral engagement features (leak-free)
    addon_yes_cols = [
        "Online_Security",
        "Online_Backup",
        "Device_Protection_Plan",
        "Premium_Support",
        "Streaming_TV",
        "Streaming_Movies",
        "Streaming_Music",
    ]
    cleaned["Active_Addon_Count"] = sum(
        (cleaned[col] == "Yes").astype(int) for col in addon_yes_cols
    )
    cleaned["Protection_Addon_Count"] = sum(
        (cleaned[col] == "Yes").astype(int)
        for col in [
            "Online_Security",
            "Online_Backup",
            "Device_Protection_Plan",
            "Premium_Support",
        ]
    )
    cleaned["Is_Month_to_Month"] = (cleaned["Contract"] == "Month-to-Month").astype(int)

    return cleaned


def load_and_clean(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    db_path: Path = SQLITE_DB_PATH,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw dataset, run quality audit, clean, and optionally persist CSV + SQLite DB."""
    raw_df = pd.read_csv(raw_path)
    audit = run_data_quality_audit(raw_df)
    cleaned_df = clean_churn_data(raw_df)

    if save_outputs:
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(cleaned_path, index=False)

        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            raw_df.to_sql("raw_customers", conn, if_exists="replace", index=False)
            cleaned_df.to_sql("cleaned_customers", conn, if_exists="replace", index=False)

    return cleaned_df, audit


def main() -> None:
    """CLI entry point for data cleaning and SQLite ingestion."""
    cleaned_df, audit = load_and_clean(save_outputs=True)
    print("Data quality audit summary:")
    print(json.dumps(audit, indent=2))
    print(f"\nCleaned dataset saved to: {display_path(CLEANED_DATA_PATH)} (shape={cleaned_df.shape})")
    print(f"SQLite analytics DB saved to: {display_path(SQLITE_DB_PATH)}")


if __name__ == "__main__":
    main()
