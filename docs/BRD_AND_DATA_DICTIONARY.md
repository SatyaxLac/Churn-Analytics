# Business Requirements Document (BRD) & Data Dictionary

## 1. Business Problem Statement & Background
Telecom subscription businesses experience compounding revenue erosion when high-ARPU customers churn voluntarily. Across this **6,418-customer portfolio**, **1,732 customers (`26.99%`)** have churned, representing **`$126,752.10` in lost Monthly Recurring Revenue (MRR)** (**`$1,521,025.20` annualized**, clean non-negative billing basis; `$126,613.10` uncleaned raw sum) and **`$3,411,960.58` in historical total revenue** (`$2,657,092.80` in base `Total_Charges`). Churned subscribers billed an average of **`$74.34/mo`** versus **`$63.03/mo`** for retained accounts.

The objective of this analytics engagement is to:
1. Establish a **single source of truth** reconciling SQL, Python, and Power BI KPIs.
2. Quantify the **true structural drivers** of churn using statistical effect sizes (Chi-square & Cramér's V) rather than volume-share illusions.
3. Build **calibrated, leak-free predictive churn pipelines** tuned to **net retention ROI** across both mature (`Stayed`) and newly acquired (`Joined`) cohorts.
4. Operationalize an **active customer risk watchlist** (`n = 4,686`) paired with testable campaign recommendations.

---

## 2. Target Stakeholders & Illustrative Requirements
> *Note: This repository analyzes a standalone benchmark telecom dataset without a live client SOW. Stakeholder roles below represent the intended enterprise audience and functional requirements.*

| Target Stakeholder | Illustrative Decision Requirement | Key Deliverable |
| :--- | :--- | :--- |
| **Retention / CRM Lead** | Segment active base into risk tiers (`Critical`, `High`, `Medium`, `Low`) and calibrate campaign threshold to net ROI | [`reports/active_customer_risk_scores.csv`](../reports/active_customer_risk_scores.csv) + ROI Sensitivity Table |
| **Product & Pricing Team** | Evaluate contract lock-in impact, Fiber Optic attrition, protection add-on stickiness, and `Deal 5` performance | Cramér's V driver ranking + `Value_Deal x Contract` cross-tab |
| **Regional Commercial Ops** | Diagnose high-churn states (`Jammu & Kashmir` `57.19%` where `72.68%` of churn cites competitor offers) | [`sql/02_churn_kpi_and_segmentation.sql`](../sql/02_churn_kpi_and_segmentation.sql) |
| **Executive Leadership / BI** | Track headline KPIs, demographic/payment splits, and MRR at risk | [`dashboards/Churn_Analytics_Dashboard.pbix`](../dashboards/Churn_Analytics_Dashboard.pbix) |
| **Data / QA Engineering** | Enforce schema invariants, anomaly isolation, leak-free preprocessing, and SQL-to-BI reconciliation | `src/` modules + `tests/` (`pytest`) + CI workflow |

---

## 3. Scope, Analytical Definitions & Assumptions
- **Portfolio Base (`n = 6,418`):**
  - `Stayed`: `4,275` (`66.61%`)
  - `Churned`: `1,732` (`26.99%` overall; `28.83%` among mature `Stayed + Churned` base)
  - `Joined`: `411` (`6.40%`) — newly acquired accounts (`$79.10` avg `Total_Charges`, `1.00` median `Implied_Billing_Months` vs. `42.55` for `Stayed`). Excluded from supervised training to avoid immature outcome bias, then scored out-of-sample via a dedicated **Onboarding Structural Pipeline** excluding cumulative lifetime billing features.
- **Data Quality Rules:**
  - **Conditional Nulls:** `Multiple_Lines` is null *only* when `Phone_Service = 'No'` (`n = 622`); the 9 internet add-on columns are null *only* when `Internet_Service = 'No'` (`n = 1,390`). Imputed deterministically as `'No Service'`.
  - **Negative `Monthly_Charge` Anomaly (`n = 107`):** Values range from `-$10.00` to `-$1.00`. Preserved in raw data, flagged via `Is_Negative_Monthly_Charge = 1`, and set to `NaN` in `Monthly_Charge_Clean` (imputed by training median inside ML pipelines and zero-floored in MRR sums).
  - **Accounting Identity:** `Total_Revenue = Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges` holds across all `6,418` records (`max diff = 1.82e-12`).
- **Explicit Business Assumptions (Used Only in ROI Scenario Modeling):**
  - Baseline assumptions (`$25` outreach cost, `30%` save rate, `6-month` retained horizon) are illustrative scenario inputs, **not** observed historical campaign results, and are sensitivity-tested across `$15–$40` offer costs and `15%–40%` save rates.

---

## 4. Data Dictionary (32 Raw Columns + 6 Engineered Features)

| Column Name | Type | Nullable (Raw) | Business Definition & QA Handling |
| :--- | :--- | :--- | :--- |
| `Customer_ID` | String (PK) | No | Unique customer identifier (`XXXXX-STA`). Excluded from ML features. |
| `Gender` | Categorical | No | `Female` / `Male`. |
| `Age` | Integer | No | Customer age in years (18–85). Binned into `Age_Group` (`<20`, `20-34`, `35-49`, `>=50` matching Power BI). |
| `Married` | Categorical | No | Marital status (`Yes` / `No`). |
| `State` | Categorical | No | Indian state/UT (22 unique values). |
| `Number_of_Referrals` | Integer | No | Count of customer referrals made (0–15). |
| `Tenure_in_Months` | Integer | No | Synthetic tenure attribute (1–36 months; flat across statuses). Binned into `Tenure_Group`. |
| `Value_Deal` | Categorical | Yes (3,548) | Promotional offer tier (`Deal 1`–`Deal 5`). Null imputed as `'No Deal'`. |
| `Phone_Service` | Categorical | No | Active landline/phone subscription (`Yes` / `No`). |
| `Multiple_Lines` | Categorical | Yes (622) | Multi-line subscription. Null when `Phone_Service = 'No'` -> `'No Service'`. |
| `Internet_Service` | Categorical | No | Active internet subscription (`Yes` / `No`). |
| `Internet_Type` | Categorical | Yes (1,390) | Connection type (`Fiber Optic`, `DSL`, `Cable`). Null -> `'No Service'`. |
| `Online_Security` | Categorical | Yes (1,390) | Security add-on (`Yes` / `No` / `'No Service'`). |
| `Online_Backup` | Categorical | Yes (1,390) | Cloud backup add-on (`Yes` / `No` / `'No Service'`). |
| `Device_Protection_Plan` | Categorical | Yes (1,390) | Hardware protection add-on (`Yes` / `No` / `'No Service'`). |
| `Premium_Support` | Categorical | Yes (1,390) | Priority tech support add-on (`Yes` / `No` / `'No Service'`). |
| `Streaming_TV` | Categorical | Yes (1,390) | TV streaming add-on (`Yes` / `No` / `'No Service'`). |
| `Streaming_Movies` | Categorical | Yes (1,390) | Movie streaming add-on (`Yes` / `No` / `'No Service'`). |
| `Streaming_Music` | Categorical | Yes (1,390) | Music streaming add-on (`Yes` / `No` / `'No Service'`). |
| `Unlimited_Data` | Categorical | Yes (1,390) | Unlimited data plan (`Yes` / `No` / `'No Service'`). |
| `Contract` | Categorical | No | Billing commitment (`Month-to-Month`, `One Year`, `Two Year`). |
| `Paperless_Billing` | Categorical | No | E-billing enrollment (`Yes` / `No`). |
| `Payment_Method` | Categorical | No | `Bank Withdrawal`, `Credit Card`, or `Mailed Check`. |
| `Monthly_Charge` | Float | No | Raw monthly recurring charge (`-$10.00` to `$118.75`). |
| `Total_Charges` | Float | No | Cumulative base subscription charges (`$18.80`–`$8,684.80`). |
| `Total_Refunds` | Float | No | Cumulative refunds issued (`$0.00`–`$49.79`). |
| `Total_Extra_Data_Charges` | Float | No | Cumulative overage data fees (`$0`–`$150`). |
| `Total_Long_Distance_Charges` | Float | No | Cumulative long-distance charges (`$0.00`–`$3,564.72`). |
| `Total_Revenue` | Float | No | Net lifetime revenue (`Total_Charges - Total_Refunds + Extra + Long_Distance`). Excluded from ML to avoid exact collinearity. |
| `Customer_Status` | Categorical | No | Target source: `Stayed` (4,275), `Churned` (1,732), `Joined` (411). |
| `Churn_Category` | Categorical | Yes (4,686) | Post-hoc exit reason category (`Competitor`, `Attitude`, `Dissatisfaction`, `Price`, `Other`). **Excluded from ML (leakage).** |
| `Churn_Reason` | Categorical | Yes (4,686) | Granular exit reason. **Excluded from ML (leakage).** |
| `Monthly_Charge_Clean` *(Eng.)* | Float | Yes (107) | Clean monthly charge (`Monthly_Charge >= 0`; negatives set to `NaN`). |
| `Is_Negative_Monthly_Charge` *(Eng.)* | Binary | No | Audit flag `1` when raw `Monthly_Charge < 0`. |
| `Active_Addon_Count` *(Eng.)* | Integer | No | Count of active paid add-ons (0–7). |
| `Protection_Addon_Count` *(Eng.)* | Integer | No | Count of security/support/backup/device protection add-ons (0–4). |
| `Is_Month_to_Month` *(Eng.)* | Binary | No | `1` if `Contract == 'Month-to-Month'`, else `0` (used for BI/EDA; omitted from ML to avoid splitting `Contract` importance). |
| `Implied_Billing_Months` *(Eng.)* | Float | Yes (107) | `Total_Charges / Monthly_Charge_Clean` diagnostic showing actual billed tenure (`Joined` median `1.00`, `Churned` `9.83`, `Stayed` `42.55`). |
