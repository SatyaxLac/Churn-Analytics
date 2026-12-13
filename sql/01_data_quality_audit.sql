-- =============================================================================
-- 01_data_quality_audit.sql
-- Purpose: Automated Data Quality & Integrity Audit for Telecom Customer Churn
-- Dialect: ANSI SQL / SQLite compatible (table: raw_customers)
-- =============================================================================

-- 1. Row count & primary key uniqueness check
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT Customer_ID) AS distinct_customer_ids,
    COUNT(*) - COUNT(DISTINCT Customer_ID) AS duplicate_id_count
FROM raw_customers;

-- 2. Missing value profile across conditionally nullable & promo fields
SELECT
    SUM(CASE WHEN Value_Deal IS NULL OR TRIM(Value_Deal) = '' THEN 1 ELSE 0 END) AS null_value_deal,
    SUM(CASE WHEN Multiple_Lines IS NULL OR TRIM(Multiple_Lines) = '' THEN 1 ELSE 0 END) AS null_multiple_lines,
    SUM(CASE WHEN Internet_Type IS NULL OR TRIM(Internet_Type) = '' THEN 1 ELSE 0 END) AS null_internet_type,
    SUM(CASE WHEN Online_Security IS NULL OR TRIM(Online_Security) = '' THEN 1 ELSE 0 END) AS null_online_security,
    SUM(CASE WHEN Premium_Support IS NULL OR TRIM(Premium_Support) = '' THEN 1 ELSE 0 END) AS null_premium_support,
    SUM(CASE WHEN Churn_Category IS NULL OR TRIM(Churn_Category) = '' THEN 1 ELSE 0 END) AS null_churn_category,
    SUM(CASE WHEN Churn_Reason IS NULL OR TRIM(Churn_Reason) = '' THEN 1 ELSE 0 END) AS null_churn_reason
FROM raw_customers;

-- 3. Conditional dependency check:
--    Are Multiple_Lines NULLs exclusively Phone_Service = 'No'?
--    Are Internet_Type NULLs exclusively Internet_Service = 'No'?
SELECT
    SUM(CASE WHEN Phone_Service = 'No' AND (Multiple_Lines IS NOT NULL AND TRIM(Multiple_Lines) <> '') THEN 1 ELSE 0 END) AS phone_no_with_multiline,
    SUM(CASE WHEN Phone_Service = 'Yes' AND (Multiple_Lines IS NULL OR TRIM(Multiple_Lines) = '') THEN 1 ELSE 0 END) AS phone_yes_missing_multiline,
    SUM(CASE WHEN Internet_Service = 'No' AND (Internet_Type IS NOT NULL AND TRIM(Internet_Type) <> '') THEN 1 ELSE 0 END) AS internet_no_with_type,
    SUM(CASE WHEN Internet_Service = 'Yes' AND (Internet_Type IS NULL OR TRIM(Internet_Type) = '') THEN 1 ELSE 0 END) AS internet_yes_missing_type
FROM raw_customers;

-- 4. Financial anomaly check: negative Monthly_Charge records
SELECT
    COUNT(*) AS negative_monthly_charge_count,
    MIN(Monthly_Charge) AS min_monthly_charge,
    MAX(Monthly_Charge) AS max_negative_monthly_charge
FROM raw_customers
WHERE Monthly_Charge < 0;

-- 5. Accounting identity check across ALL rows (returns 0 mismatches & exact max diff):
--    Total_Revenue = Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges
SELECT
    SUM(CASE WHEN ABS(Total_Revenue - (Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges)) > 0.01 THEN 1 ELSE 0 END) AS revenue_mismatch_count,
    ROUND(MAX(ABS(Total_Revenue - (Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges))), 6) AS max_abs_diff
FROM raw_customers;

-- 6. Post-hoc churn label integrity check:
--    Churn_Category / Churn_Reason should only exist when Customer_Status = 'Churned'
SELECT
    Customer_Status,
    COUNT(*) AS row_count,
    SUM(CASE WHEN Churn_Category IS NOT NULL AND TRIM(Churn_Category) <> '' THEN 1 ELSE 0 END) AS populated_churn_category
FROM raw_customers
GROUP BY Customer_Status;
