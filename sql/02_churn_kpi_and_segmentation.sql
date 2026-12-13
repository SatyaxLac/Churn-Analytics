-- =============================================================================
-- 02_churn_kpi_and_segmentation.sql
-- Purpose: Executive KPIs, CTE/Window Segmentations & Active Retention Watchlist
-- Dialect: ANSI SQL / SQLite compatible (table: cleaned_customers)
-- =============================================================================

-- 1. Executive KPI Summary (Reconciles with Power BI Dashboard Top Cards)
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Joined' THEN 1 ELSE 0 END) AS new_joiners,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS total_churned,
    SUM(CASE WHEN Customer_Status = 'Stayed' THEN 1 ELSE 0 END) AS total_stayed,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS overall_churn_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) /
          NULLIF(SUM(CASE WHEN Customer_Status IN ('Churned', 'Stayed') THEN 1 ELSE 0 END), 0), 2) AS mature_base_churn_rate_pct,
    ROUND(SUM(CASE WHEN Customer_Status = 'Churned' THEN COALESCE(Monthly_Charge_Clean, 0) ELSE 0 END), 2) AS churned_mrr_monthly,
    ROUND(12.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN COALESCE(Monthly_Charge_Clean, 0) ELSE 0 END), 2) AS churned_arr_annualized,
    ROUND(SUM(CASE WHEN Customer_Status = 'Churned' THEN Total_Revenue ELSE 0 END), 2) AS churned_historical_revenue
FROM cleaned_customers;

-- 2. Contract Type Segmentation (CTE + Window Function for Share of Churn)
WITH contract_agg AS (
    SELECT
        Contract,
        COUNT(*) AS total_customers,
        SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
        ROUND(SUM(CASE WHEN Customer_Status = 'Churned' THEN COALESCE(Monthly_Charge_Clean, 0) ELSE 0 END), 2) AS churned_mrr
    FROM cleaned_customers
    GROUP BY Contract
)
SELECT
    Contract,
    total_customers,
    churned_customers,
    ROUND(100.0 * churned_customers / total_customers, 2) AS churn_rate_pct,
    ROUND(100.0 * churned_customers / SUM(churned_customers) OVER (), 2) AS share_of_total_churn_pct,
    churned_mrr
FROM contract_agg
ORDER BY churn_rate_pct DESC;

-- 3. Tenure Group Segmentation (Matching Power BI Dashboard Buckets)
SELECT
    Tenure_Group,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM cleaned_customers
GROUP BY Tenure_Group
ORDER BY
    CASE Tenure_Group
        WHEN '< 6 Months' THEN 1
        WHEN '6-12 Months' THEN 2
        WHEN '12-18 Months' THEN 3
        WHEN '18-24 Months' THEN 4
        WHEN '>= 24 Months' THEN 5
        ELSE 6
    END;

-- 4. Age Group Segmentation (Aligned to Power BI Boundaries: <20, 20-34, 35-49, >=50)
SELECT
    Age_Group,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM cleaned_customers
GROUP BY Age_Group
ORDER BY
    CASE Age_Group
        WHEN '<20' THEN 1
        WHEN '20-34' THEN 2
        WHEN '35-49' THEN 3
        WHEN '>=50' THEN 4
        ELSE 5
    END;

-- 5. Gender Comparison (Window Function: Share of Churn vs. True Churn Rate)
WITH gender_agg AS (
    SELECT
        Gender,
        COUNT(*) AS total_customers,
        SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers
    FROM cleaned_customers
    GROUP BY Gender
)
SELECT
    Gender,
    total_customers,
    churned_customers,
    ROUND(100.0 * churned_customers / total_customers, 2) AS churn_rate_pct,
    ROUND(100.0 * churned_customers / SUM(churned_customers) OVER (), 2) AS share_of_total_churn_pct
FROM gender_agg
ORDER BY churn_rate_pct DESC;

-- 6. Internet Type & Security Add-On Impact
SELECT
    Internet_Type,
    Online_Security,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM cleaned_customers
GROUP BY Internet_Type, Online_Security
ORDER BY churn_rate_pct DESC;

-- 7. Payment Method Segmentation
SELECT
    Payment_Method,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM cleaned_customers
GROUP BY Payment_Method
ORDER BY churn_rate_pct DESC;

-- 8. Top 10 High-Churn States (Minimum 30 customers for statistical stability)
SELECT
    State,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN Customer_Status = 'Churned' THEN COALESCE(Monthly_Charge_Clean, 0) ELSE 0 END), 2) AS churned_mrr
FROM cleaned_customers
GROUP BY State
HAVING COUNT(*) >= 30
ORDER BY churn_rate_pct DESC
LIMIT 10;

-- 9. Value Deal x Contract Interaction (Isolating Deal 5 vs Contract Confounding)
SELECT
    Value_Deal,
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Customer_Status = 'Joined' THEN 1 ELSE 0 END) AS joined_customers,
    SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Customer_Status = 'Churned' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM cleaned_customers
GROUP BY Value_Deal, Contract
HAVING COUNT(*) >= 25
ORDER BY churn_rate_pct DESC;

-- 10. Churn Category Breakdown (CTE + Window Share)
WITH cat_agg AS (
    SELECT
        Churn_Category,
        COUNT(*) AS churned_customers
    FROM cleaned_customers
    WHERE Customer_Status = 'Churned'
    GROUP BY Churn_Category
)
SELECT
    Churn_Category,
    churned_customers,
    ROUND(100.0 * churned_customers / SUM(churned_customers) OVER (), 2) AS pct_of_churn
FROM cat_agg
ORDER BY churned_customers DESC;

-- 11. Active High-Risk Cohort Watchlist (Targetable for Immediate Retention)
SELECT
    Customer_ID,
    State,
    Age,
    Contract,
    Internet_Type,
    Online_Security,
    Premium_Support,
    Payment_Method,
    ROUND(COALESCE(Monthly_Charge_Clean, 0), 2) AS Monthly_Charge_Clean,
    Customer_Status
FROM cleaned_customers
WHERE Customer_Status IN ('Stayed', 'Joined')
  AND Contract = 'Month-to-Month'
  AND Internet_Type = 'Fiber Optic'
  AND Online_Security = 'No'
  AND Premium_Support = 'No'
ORDER BY Monthly_Charge_Clean DESC
LIMIT 25;
