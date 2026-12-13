# Business Requirements Document (BRD) & Data Dictionary

## 1. Business Problem Statement
Telecom subscription businesses face high customer acquisition costs (CAC) and recurring revenue erosion from voluntary customer churn. In this portfolio of **6,418 customers**, **1,732 customers (27.0%)** have churned, representing **$126,613.10 in lost Monthly Recurring Revenue (MRR)** (~**$1.52M annualized**) and **$2,657,092.80 in historical charges** among churned accounts.

The objective of this analytics engagement is to:
1. Establish a **single source of truth** reconciling SQL, Python, and Power BI KPIs.
2. Quantify the **true structural drivers** of churn using statistical effect sizes rather than surface-level visual volume shares.
3. Build a **leak-free predictive churn model** calibrated to **net retention ROI** rather than raw accuracy alone.
4. Operationalize an **active customer risk watchlist** (`Stayed` + `Joined`, `n = 4,686`) for targeted retention outreach.

---

## 2. Stakeholders & Success Metrics
| Stakeholder | Primary Need | Key Deliverable |
| :--- | :--- | :--- |
| **VP of Retention / CRM** | Identify high-risk active cohorts & optimize campaign spend | Active Risk Watchlist (`reports/active_customer_risk_scores.csv`) + ROI threshold curve |
| **Product & Network Ops** | Understand service-level dissatisfaction (e.g., Fiber Optic, add-ons) | Cramér's V driver ranking + Churn Reason Pareto analysis |
| **Executive Leadership / BI** | Reliable headline KPIs, regional hotspots, and revenue-at-risk | Reconciled SQL KPIs + Power BI Summary Dashboard |
| **Data / QA Engineering** | Reproducible, leak-free pipelines with automated quality gates | Modular `src/` package + `pytest` QA suite |

---

## 3. Scope & Analytical Definitions
- **Portfolio Base (`n = 6,418`)**:
  - `Stayed`: 4,275 (66.61%)
  - `Churned`: 1,732 (26.99% overall; 28.83% among mature `Stayed + Churned` base)
  - `Joined`: 411 (6.40%) — recently acquired customers (avg `Total_Charges` = $79.10 vs. $2,794.35 for `Stayed`). Excluded from supervised binary classifier training to prevent immature outcome bias, then **scored out-of-sample** for early-warning onboarding interventions.
- **Data Quality Rules**:
  - **Conditional Nulls**: `Multiple_Lines` is null *only* when `Phone_Service = 'No'` (`n = 622`); the 9 internet add-on columns are null *only* when `Internet_Service = 'No'` (`n = 1,390`). Imputed deterministically as `'No Service'`.
  - **Negative `Monthly_Charge` Anomaly (`n = 107`)**: Values range from `-$10.00` to `-$1.00`. Preserved in raw data, flagged via `Is_Negative_Monthly_Charge = 1`, and set to `NaN` in `Monthly_Charge_Clean` (imputed by training median inside the ML pipeline and zero-floored in MRR sums).
  - **Accounting Identity**: `Total_Revenue = Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges` holds across all 6,418 records (`max diff < 1e-6`).

---

## 4. Data Dictionary (32 Raw Columns + Engineered Features)

| Column Name | Type | Nullable (Raw) | Business Definition & QA Handling |
| :--- | :--- | :--- | :--- |
| `Customer_ID` | String (PK) | No | Unique customer identifier (`XXXXX-STA`). Excluded from ML features. |
| `Gender` | Categorical | No | `Female` / `Male`. |
| `Age` | Integer | No | Customer age in years (18–85). Binned into `Age_Group` (`<20`, `20-34`, `35-49`, `>=50` matching Power BI). |
| `Married` | Categorical | No | Marital status (`Yes` / `No`). |
| `State` | Categorical | No | Indian state/UT (22 unique values). |
| `Number_of_Referrals` | Integer | No | Count of customer referrals made (0–15). |
| `Tenure_in_Months` | Integer | No | Customer tenure attribute (1–36 months). Binned into `Tenure_Group`. |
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
