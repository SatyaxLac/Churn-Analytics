# Telecom Customer Churn Analytics & Retention ROI

[![QA Checks](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB)](https://www.python.org/)
[![SQLite](https://img.shields.io/badge/SQL-SQLite%20%26%20ANSI%20SQL-003B57)](sql/)
[![scikit-learn & XGBoost](https://img.shields.io/badge/ML-Calibrated%20XGBoost-F7931E)](src/train_model.py)
[![Power BI](https://img.shields.io/badge/BI-Power%20BI-F2C811)](dashboards/Churn_Analytics_Dashboard.pbix)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 1. Executive Summary

This project analyzes **6,418 telecom customer accounts** using **SQL**, **Python**, **Power BI**, and **calibrated gradient-boosted classification (`XGBoost`)** to diagnose voluntary churn, quantify monthly recurring revenue (MRR) exposure, and prioritize active accounts for retention outreach.

Across the portfolio, **1,732 customers (`26.99%`)** have churned, representing **`$126,752.10/month`** in lost MRR (**`$1,521,025.20` annualized**) on a clean non-negative billing basis. Statistical effect-size testing (`Cramér's V`) establishes that **contract type (`V = 0.5095`)**, **security/support add-ons (`V = 0.3635` / `0.3566`)**, and **internet connection type (`V = 0.2943`)**—rather than customer gender or tenure—separate churned from retained customers. On a held-out test split (`n = 1,202`), a leak-free, sigmoid-calibrated `XGBoost` pipeline achieves **`0.8931` ROC-AUC** (`0.8216` PR-AUC, `85.02%` accuracy, `0.1099` Brier score), and a companion non-cumulative structural pipeline (`0.8780` ROC-AUC) scores newly onboarded `Joined` accounts without cumulative-spend bias.

---

## 2. Business Problem

Subscription telecom providers face compounding revenue loss when high-bill customers exit before recovering acquisition and onboarding costs:
- **High-ARPU Attrition:** Churned accounts billed an average of **`$74.34/month`** versus **`$63.03/month`** for retained (`Stayed`) accounts (`+$11.31/month` gap).
- **Competitor Poaching:** **`43.94%` (`761 / 1,732`)** of churned customers exited due to competitor offers, devices, speeds, or data allowances; another **`34.70%` (`601 / 1,732`)** cited support attitude or service dissatisfaction.
- **Unfocused Retention Risk:** Treating churn as uniform across demographics or tenure bands wastes retention incentives on low-risk segments while missing high-value `Month-to-Month` and `Fiber Optic` accounts lacking protection add-ons.

---

## 3. Project Objectives

1. **Reconcile Metrics Across Tools:** Establish a single verified set of customer counts, churn rates, and MRR figures across raw CSV data, SQLite SQL queries, Python scripts, and Power BI.
2. **Isolate True Churn Drivers:** Quantify statistical significance and effect sizes (`Chi-square` and bias-corrected `Cramér's V`) across contract, service, payment, demographic, and regional segments.
3. **Eliminate Data Leakage & Scoring Bias:** Replace full-dataset label encoding with leak-free `scikit-learn` pipelines, calibrate predicted probabilities, and separate newly acquired (`Joined`) scoring from mature (`Stayed`) scoring.
4. **Operationalize Prioritized Outreach:** Produce a scored active customer watchlist ([`reports/active_customer_risk_scores.csv`](reports/active_customer_risk_scores.csv)) and evaluate decision thresholds against explicit retention-economics assumptions.

---

## 4. Business Questions

1. How many customers have churned, and how much monthly and annualized recurring revenue is lost or actively exposed?
2. Which account, contract, service, and payment attributes genuinely drive churn, and which commonly cited patterns (e.g., gender volume share, tenure buckets) are misleading?
3. Why do promotional `Deal 5` (`53.79%` churn) and `Fiber Optic` (`41.10%` churn) segments underperform?
4. What explains regional outliers such as `Jammu & Kashmir` (`57.19%` churn)?
5. Which active customers (`Stayed` and `Joined`) carry the highest expected 6-month revenue at risk, and at what probability cutoff does proactive retention outreach remain net-positive?

---

## 5. Dataset Description and Source

- **Dataset Location:** [`data/raw/customer_churn_dataset.csv`](data/raw/customer_churn_dataset.csv)
- **Scale & Scope:** `6,418` customer rows × `32` columns covering telecom subscribers across `22` Indian states and union territories (`0` duplicate rows, `0` duplicate `Customer_ID` values).
- **Customer Status Breakdown:**
  - `Stayed`: **`4,275`** (`66.61%`)
  - `Churned`: **`1,732`** (`26.99%` overall; `28.83%` among mature `Stayed + Churned` accounts)
  - `Joined`: **`411`** (`6.40%`) — recently acquired accounts (`$79.10` average `Total_Charges`, `1.00` median implied billed month)
- **Attribute Groups:** Demographics (`Gender`, `Age`, `Married`, `State`), account & tenure (`Tenure_in_Months`, `Number_of_Referrals`, `Contract`, `Value_Deal`, `Paperless_Billing`, `Payment_Method`), subscribed services (`Phone_Service`, `Multiple_Lines`, `Internet_Service`, `Internet_Type`, and 8 add-on flags), billing (`Monthly_Charge`, `Total_Charges`, `Total_Refunds`, `Total_Extra_Data_Charges`, `Total_Long_Distance_Charges`, `Total_Revenue`), and outcomes (`Customer_Status`, `Churn_Category`, `Churn_Reason`). Full field definitions are documented in [`docs/BRD_AND_DATA_DICTIONARY.md`](docs/BRD_AND_DATA_DICTIONARY.md).

---

## 6. Tools and Technologies

| Layer | Tools Used | Purpose in Project |
| :--- | :--- | :--- |
| **Data Storage & SQL** | SQLite, ANSI SQL (`WITH` CTEs, window functions) | Automated data quality audit and BI KPI reconciliation ([`sql/`](sql/)) |
| **Data Processing & Stats** | Python 3.13, `pandas`, `numpy`, `scipy` | Deterministic cleaning, anomaly flagging, Chi-square & Cramér's V testing |
| **Machine Learning** | `scikit-learn`, `xgboost`, `joblib` | Leak-free `ColumnTransformer` pipelines, `CalibratedClassifierCV`, ROI tuning |
| **Visualization & BI** | Power BI Desktop, `matplotlib`, `seaborn` | Executive BI dashboard ([`dashboards/`](dashboards/)) and 8 analytical charts ([`reports/figures/`](reports/figures/)) |
| **Notebooks & Testing** | Jupyter (`nbformat`, `nbclient`), `pytest`, GitHub Actions | Executed exploratory/modeling notebooks and 7 automated QA tests |

---

## 7. Project Workflow

```text
data/raw/customer_churn_dataset.csv (6,418 x 32)
  │
  ▼  src/data_cleaning.py
  ├── Validates schema, Customer_ID uniqueness & Total_Revenue accounting identity
  ├── Conditionally imputes 'No Service' / 'No Deal' and flags 107 negative charges
  └── Outputs: data/processed/churn_cleaned.csv + data/processed/churn_analytics.db
        │
        ├──► sql/01_data_quality_audit.sql & sql/02_churn_kpi_and_segmentation.sql
        │       └── Reconciles Power BI KPIs via CTEs & window functions
        │
        ├──► src/kpi_analysis.py & notebooks/01_exploratory_data_analysis.ipynb
        │       └── Computes Chi-square, Cramér's V, MRR exposure & 4 EDA figures
        │
        └──► src/train_model.py & src/predict.py & notebooks/02_churn_prediction_modeling.ipynb
                ├── Benchmarks 4 models (5-fold Stratified CV on 4,805 train / 1,202 test)
                ├── Calibrates winning XGBoost + companion Onboarding Structural pipeline
                ├── Optimizes ROI threshold (0.20) & builds 3x4 sensitivity grid
                └── Scores 4,686 active accounts -> reports/active_customer_risk_scores.csv
```

---

## 8. Data Cleaning and Preprocessing

Implemented deterministically in [`src/data_cleaning.py`](src/data_cleaning.py) and audited in [`sql/01_data_quality_audit.sql`](sql/01_data_quality_audit.sql):
1. **Conditional Null Imputation:** Verified that `Multiple_Lines` is null (`n = 622`) *only* when `Phone_Service = 'No'`, and the 9 internet add-on columns are null (`n = 1,390`) *only* when `Internet_Service = 'No'`. Imputed missing service flags as `'No Service'` and missing `Value_Deal` (`n = 3,548`) as `'No Deal'`.
2. **Negative `Monthly_Charge` Isolation (`n = 107`):** Raw `Monthly_Charge` contains 107 values between `-$10.00` and `-$1.00`. Raw values are preserved for auditability, flagged via `Is_Negative_Monthly_Charge = 1`, and isolated as `NaN` in `Monthly_Charge_Clean` (imputed by training-fold median inside ML pipelines and zero-floored in MRR sums).
3. **Accounting Identity Verification:** Confirmed `Total_Revenue = Total_Charges - Total_Refunds + Total_Extra_Data_Charges + Total_Long_Distance_Charges` across all `6,418` rows (`max_abs_diff = 1.82e-12`).
4. **BI-Aligned Grouping & Diagnostics:** Aligned `Age_Group` (`<20`, `20-34`, `35-49`, `>=50`) and `Tenure_Group` (`< 6 Months` through `>= 24 Months`) to match Power BI visuals, and added `Implied_Billing_Months = Total_Charges / Monthly_Charge_Clean`.
5. **Leakage Prevention:** Excluded `Customer_ID`, `Customer_Status`, post-hoc exit fields (`Churn_Category`, `Churn_Reason`), and exact linear-sum `Total_Revenue` from ML features. All imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` steps run strictly inside `Pipeline` folds after the 80/20 stratified split.

---

## 9. Analysis Methodology

- **Descriptive & SQL Segmentation:** Executed 11 SQL analytical queries using CTEs and `SUM(...) OVER ()` window functions to reconcile headline KPIs, segment churn rates, share of churn, and `Value_Deal x Contract` interactions.
- **Statistical Hypothesis Testing:** Evaluated categorical drivers on mature accounts (`Stayed` vs. `Churned`, `n = 6,007`) using Pearson's Chi-square test and bias-corrected **Cramér's V** effect size.
- **Dual-Cohort Supervised Modeling:**
  - **Mature Base Model:** Benchmarked `Logistic Regression`, `Random Forest`, `HistGradientBoosting`, and `XGBoost` via 5-fold Stratified CV (`4,805` train / `1,202` test), then applied 5-fold sigmoid calibration (`CalibratedClassifierCV`) to remove `scale_pos_weight` probability inflation.
  - **Onboarding Structural Model (`Joined`):** Trained a companion calibrated `XGBoost` pipeline excluding cumulative lifetime billing totals (`Total_Charges`, `Total_Refunds`, `Total_Extra_Data_Charges`, `Total_Long_Distance_Charges`) so newly joined accounts (`$79.10` avg `Total_Charges`) are scored on contract, pricing, and service-adoption risk rather than low cumulative spend.
- **Threshold Calibration:** Swept probability cutoffs on out-of-fold CV probabilities to maximize expected 6-month net retention value, followed by a 3×4 cost/save-rate sensitivity analysis.

---

## 10. Key Performance Indicators

| KPI | Observed Value | Definition / Notes |
| :--- | :---: | :--- |
| **Total Customers** | **6,418** | Complete portfolio (`Stayed`: `4,275`, `Churned`: `1,732`, `Joined`: `411`) |
| **Overall Churn Rate** | **26.99%** | `1,732 / 6,418` (displays as `27.0%` in Power BI) |
| **Mature Base Churn Rate** | **28.83%** | `1,732 / 6,007` excluding immature `Joined` cohort |
| **Churned MRR (Clean Basis)** | **$126,752.10 / mo** | Sum of non-negative `Monthly_Charge_Clean` across `1,732` churned accounts (`$1,521,025.20` ARR) |
| **Active Portfolio MRR** | **$282,362.00 / mo** | Clean recurring monthly billing across `4,686` active (`Stayed` + `Joined`) accounts |
| **Churned Historical Revenue** | **$3,411,960.58** | Cumulative `Total_Revenue` historically billed by churned accounts (`$19,471,390.41` portfolio total) |
| **Rule-Based High-Risk Cohort** | **410 accounts** | Active + Month-to-Month + Fiber Optic + No Online Security + No Premium Support (`$34,160.45/mo` MRR) |
| **Model Risk Watchlist (Critical + High)** | **357 accounts** | `84` Critical (`>=70%`) + `273` High (`50–69%`) totaling **`$24,416.50/mo` MRR** |

---

## 11. Dashboard Preview

![Power BI Churn Analytics Dashboard](dashboards/churn_dashboard_preview.png)

All top-line KPIs (`6,418` Total Customers, `411` New Joiners, `1,732` Total Churn, `27.0%` Churn Rate) and dimensional splits (`Contract`: `46.5%` / `11.0%` / `2.7%`; `Age_Group`: `23.5%` / `24.0%` / `31.0%`; `Tenure_Group`: `26.4%`–`27.5%`; `Jammu & Kashmir`: `57.2%`) reconcile against [`sql/02_churn_kpi_and_segmentation.sql`](sql/02_churn_kpi_and_segmentation.sql) and [`tests/test_sql_kpis.py`](tests/test_sql_kpis.py). Suggested v2 visual refinements for the `.pbix` file are documented in [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md).

---

## 12. Key Findings and Insights

### Statistical Churn Drivers (`n = 6,007` Mature Accounts)

| Driver Feature | Chi-Square | p-value | Cramér's V | Key Segment Contrast |
| :--- | :---: | :---: | :---: | :--- |
| `Contract` | `1,561.13` | `< 1e-300` | **`0.5095`** | Month-to-Month **`46.53%`** vs. One Year `11.04%` vs. Two Year **`2.73%`** |
| `Online_Security` | `795.62` | `1.71e-173` | **`0.3635`** | No **`42.35%`** vs. Yes **`14.58%`** |
| `Premium_Support` | `765.69` | `5.41e-167` | **`0.3566`** | No **`42.15%`** vs. Yes **`15.41%`** |
| `Value_Deal` | `653.82` | `4.73e-139` | **`0.3287`** | Deal 5 **`53.79%`** vs. Deal 1 **`7.46%`** (confounded by 90.0% M2M mix) |
| `Internet_Type` | `523.20` | `4.47e-113` | **`0.2943`** | Fiber Optic **`41.10%`** vs. Cable `25.72%` vs. DSL `19.37%` |
| `Payment_Method` | `295.01` | `8.69e-65` | **`0.2209`** | Mailed Check **`37.82%`** / Bank Withdrawal `34.43%` vs. Credit Card **`14.80%`** |
| `State` | `170.44` | `2.12e-25` | **`0.1577`** | Jammu & Kashmir **`57.19%`** (`183 / 320`); Assam `38.13%`; Jharkhand `34.51%` |
| `Age_Group` | `43.66` | `1.78e-09` | **`0.0823`** | Age `>=50` **`31.04%`** vs. `20–34` (`23.54%`) & `35–49` (`24.02%`) |
| `Gender` | `1.52` | `0.2178` | `0.0093` | Female `27.45%` vs. Male `26.20%` (**not statistically significant**) |
| `Tenure_Group` | `1.00` | `0.9093` | `0.0000` | Flat `26.08%–27.50%` across all tenure bands (**not significant**) |

![Churn Driver Effect Sizes](reports/figures/01_churn_driver_effect_sizes.png)

![Contract and Security Churn](reports/figures/02_contract_and_security_churn.png)

**Core Analytical Takeaways:**
1. **Month-to-Month Contracts Drive Nearly All Churn:** `Month-to-Month` accounts (`n = 3,286`) produce **`88.28%` (`1,529 / 1,732`)** of all churned customers and **`$109,539.45/month`** in lost MRR.
2. **Fiber Optic & Protection Gaps Compound Risk:** `Fiber Optic` accounts generate **`65.59%` (`1,136 / 1,732`)** of churn (`$98,852.45/month` lost MRR). Among `Fiber Optic` subscribers without `Online_Security` (`n = 2,013`), churn reaches **`48.78%`**.
3. **Regional Outlier Driven by Competitive Offers:** In `Jammu & Kashmir` (`57.19%` churn), **`77.05%` (`141 / 183`)** of exits are categorized as `Competitor`, with **`72.68%` (`133 / 183`)** specifically citing `"Competitor made better offer"`.
4. **Synthetic Tenure vs. Actual Billed Duration:** While `Tenure_in_Months` (`1–36`) shows zero churn separation, `Implied_Billing_Months` (`Total_Charges / Monthly_Charge_Clean`) cleanly differentiates cohorts: median **`42.55`** months (`Stayed`), **`9.83`** months (`Churned`), and **`1.00`** month (`Joined`).
5. **Active Watchlist Concentration:** Within the `357` active `Critical` (`84`) and `High` (`273`) risk accounts (`$24,416.50/month` MRR), **`99.4%` (`355 / 357`)** are `Month-to-Month`, **`82.4%` (`294 / 357`)** lack `Online_Security`, **`78.2%` (`279 / 357`)** do not use `Credit Card` autopay, and **`63.0%` (`225 / 357`)** are `Fiber Optic` subscribers.

### Predictive Model Benchmark (`n = 1,202` Held-Out Test Set)

| Model | CV ROC-AUC (Base) | Test Acc (`0.50`) | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated XGBoost (Mature)** | `0.9040` | **`85.02%`** | **`80.59%`** | `63.40%` | `70.97%` | **`0.8931`** | **`0.8216`** | **`0.1099`** |
| **Calibrated Structural XGBoost (`Joined`)** | — | `83.44%` | `73.57%` | `66.57%` | `69.89%` | `0.8780` | `0.7735` | `0.1216` |
| **HistGradientBoosting (Base)** | `0.9021` | `81.61%` | `65.44%` | `76.95%` | `70.73%` | `0.8892` | `0.8152` | `0.1239` |
| **Random Forest (Base)** | `0.9014` | `81.86%` | `65.39%` | `78.96%` | **`71.54%`** | `0.8906` | `0.8075` | `0.1273` |
| **Logistic Regression (Base)** | `0.8836` | `78.12%` | `58.79%` | **`80.98%`** | `68.12%` | `0.8728` | `0.7579` | `0.1461` |

![Model Comparison](reports/figures/05_model_comparison.png)

![Permutation Feature Importance](reports/figures/08_permutation_feature_importance.png)

---

## 13. Actionable Business Recommendations

1. **Month-to-Month to Annual Contract Migration:** Target the **410 active Month-to-Month `Fiber Optic` customers** without `Online_Security` or `Premium_Support` (`$34,160.45/month` MRR) with a 12-month contract upgrade incentive (e.g., 1 month loyalty credit or rate lock). Measure 90-day contract conversion and churn differential against a randomized holdout group.
2. **Protection & Support Bundling for High-Risk Watchlist:** Offer a 90-day complimentary `Online_Security` + `Premium_Support` bundle to the **`357` active `Critical`/`High` accounts** (`$24,416.50/month` MRR), where `82.4%` currently lack `Online_Security`.
3. **Localized Competitive Retention in Outlier States:** Deploy competitive offer-matching and device-retention promotions in `Jammu & Kashmir` (`57.19%` churn, `72.68%` citing competitor offers), followed by `Assam` (`38.13%`) and `Jharkhand` (`34.51%`).
4. **Autopay Conversion & `Deal 5` Onboarding Check-Ins:** Incentivize `Bank Withdrawal` and `Mailed Check` accounts (`78.2%` of the Critical/High watchlist) to adopt `Credit Card` autopay (churn `14.80%` vs. `34.43%–37.82%`), and institute Day-30 onboarding outreach for the **`160` newly joined `Deal 5` accounts**.

---

## 14. Business Impact and Value

> *Note: Because historical campaign costs, gross margins, and retention conversion rates are not present in the source dataset, financial impact below reflects conditional scenario modeling on the `n = 1,202` held-out test set rather than realized campaign results.*

- **Observed Model Targeting (`Threshold = 0.20`):** Tuning on out-of-fold calibrated probabilities raises test-set churn recall from `63.40%` (at `0.50`) to **`86.74%`** (`301 / 347` true churners captured; `56.37%` precision).
- **Baseline Scenario Assumptions:** `$25` outreach cost per targeted account, `30%` incremental save rate among true churners, and a `6-month` retained revenue horizon yields **`$28,086.18`** expected 6-month net retention value on the `1,202`-account test set (versus `$23,082.54` at `0.50`).
- **Sensitivity Across Assumptions (`Offer Cost` × `Assumed Save Rate`):**

| Offer Cost \ Save Rate | `15%` Save Rate | `25%` Save Rate | `30%` Save Rate (Base) | `40%` Save Rate |
| :---: | :---: | :---: | :---: | :---: |
| **$15 / customer** | `$12,708.09` | `$26,520.15` | `$33,426.18` | `$47,238.24` |
| **$25 / customer** | `$7,368.09` | `$21,180.15` | **`$28,086.18`** | `$41,898.24` |
| **$40 / customer** | `-$641.91` | `$13,170.15` | `$20,076.18` | `$33,888.24` |

![Confusion Matrix and ROI Curve](reports/figures/07_confusion_matrix_and_threshold_roi.png)

---

## 15. Repository Structure

```text
Churn-Analytics/
├── .github/workflows/ci.yml               # GitHub Actions QA workflow
├── dashboards/
│   ├── Churn_Analytics_Dashboard.pbix     # Power BI workbook
│   └── churn_dashboard_preview.png        # Exported dashboard snapshot
├── data/
│   ├── raw/customer_churn_dataset.csv     # Immutable raw dataset (6,418 x 32)
│   └── processed/churn_cleaned.csv        # Cleaned analytical dataset (SQLite .db gitignored)
├── docs/
│   ├── AUDIT_AND_IMPROVEMENT_REPORT.md    # BA, DA & QA audit log
│   ├── BRD_AND_DATA_DICTIONARY.md         # Business requirements & 38-field dictionary
│   └── POWER_BI_NOTES.md                  # DAX measures & BI UX review
├── models/
│   ├── churn_model_pipeline.joblib        # Calibrated dual-cohort XGBoost bundle
│   └── model_metrics.json                 # CV/test metrics & sensitivity matrix
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb # Executed EDA & Cramér's V notebook
│   └── 02_churn_prediction_modeling.ipynb # Executed modeling & watchlist notebook
├── reports/
│   ├── figures/                           # 8 generated EDA & ML PNG figures
│   ├── kpi_summary.json                   # Reconciled KPIs & statistical outputs
│   └── active_customer_risk_scores.csv    # Scored active watchlist (n = 4,686)
├── sql/
│   ├── 01_data_quality_audit.sql          # Schema, anomaly & accounting SQL checks
│   └── 02_churn_kpi_and_segmentation.sql  # CTE & window-function KPI queries
├── src/
│   ├── __init__.py
│   ├── config.py                          # Portable relative paths & ROI constants
│   ├── data_cleaning.py                   # Validation, imputation & SQLite load
│   ├── sql_runner.py                      # Executes SQL scripts against SQLite DB
│   ├── kpi_analysis.py                    # Statistical tests, KPIs & EDA charts
│   ├── train_model.py                     # CV benchmark, calibration & ROI tuning
│   └── predict.py                         # Dual-cohort active customer scoring CLI
├── tests/
│   ├── test_data_quality.py               # Schema & cleaning invariant tests
│   ├── test_sql_kpis.py                   # SQL-to-Power BI reconciliation tests
│   └── test_pipeline.py                   # Dual-cohort inference & quality-gate tests
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## 16. Installation and Execution Instructions

```bash
# 1. Clone the repository
git clone https://github.com/SatyaxLac/Churn-Analytics.git
cd Churn-Analytics

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run data cleaning, SQL audit/KPIs, EDA figures, model training, and scoring
python -m src.data_cleaning
python -m src.sql_runner
python -m src.kpi_analysis
python -m src.train_model
python -m src.predict

# 5. Execute the automated QA test suite
pytest -v
```

---

## 17. Limitations

- **Cross-Sectional Snapshot:** Without event timestamps or monthly panel history, time-to-churn survival modeling and cohort decay curves cannot be estimated.
- **Observational Correlation vs. Causation:** High retention among `Online_Security` or `Credit Card` users may reflect self-selection in addition to product stickiness.
- **Synthetic `Tenure_in_Months` Field:** `Tenure_in_Months` (`1–36`) is decoupled from actual billed history (`Implied_Billing_Months`), limiting tenure-based lifecycle analysis.
- **Power BI `.pbix` Visual Refresh Pending:** Visual layout refinements identified during QA (zero-anchoring the Tenure chart axis, removing the stray `0` category, widening the Services matrix) require Power BI Desktop GUI and remain documented in [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md).

---

## 18. Future Improvements

- **Randomized A/B Holdout Pilots:** Measure true incremental save rates and uplift across `Critical`/`High` watchlist offers before scaling incentives.
- **Longitudinal Panel & Survival Analysis:** Ingest monthly billing snapshots to model hazard rates and time-to-churn directly.
- **Contribution-Margin CLV Weighting:** Integrate gross margins and channel CAC so threshold optimization targets net profit rather than gross MRR.
- **Power BI v2 Export:** Apply the documented visual UX fixes inside Power BI Desktop and re-export the dashboard preview.

---

## 19. Author Information

- **Author:** SatyaxLac
- **GitHub:** [https://github.com/SatyaxLac/Churn-Analytics](https://github.com/SatyaxLac/Churn-Analytics)
- **Contact:** satyapr532@gmail.com
- **License:** [MIT License](LICENSE)
