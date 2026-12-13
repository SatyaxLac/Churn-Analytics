# Customer Churn Analytics & Retention ROI — End-to-End SQL, Python, ML & Power BI

[![QA Checks](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite / ANSI SQL](https://img.shields.io/badge/SQL-Audit%20%26%20KPIs-003B57?logo=sqlite&logoColor=white)](sql/)
[![scikit-learn & XGBoost](https://img.shields.io/badge/ML-Calibrated%20XGBoost-F7931E)](src/train_model.py)
[![Power BI](https://img.shields.io/badge/BI-Power%20BI-F2C811?logo=powerbi&logoColor=black)](dashboards/Churn_Analytics_Dashboard.pbix)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Business Analytics, Data Engineering, and Predictive Modeling** solution analyzing **6,418 telecom customer accounts** to quantify churn revenue exposure, isolate statistically significant attrition drivers, predict churn with calibrated dual-cohort ML pipelines, and prioritize active high-risk customers for ROI-positive retention campaigns.

---

## Executive Snapshot

| Metric | Verified Value | Business Context |
| :--- | :---: | :--- |
| **Total Customer Portfolio** | **6,418** | `4,275` Stayed (66.61%) · `1,732` Churned (26.99%) · `411` Joined (6.40%) |
| **Overall Churn Rate** | **26.99%** | Reconciles directly with Power BI (`27.0%`); mature-base rate (`Stayed + Churned`) is **28.83%** |
| **Churned Monthly Recurring Revenue** | **$126,752.10 / mo** | **$1,521,025.20 annualized MRR lost** (clean non-negative billing basis) |
| **Active High-Risk Cohort** | **410 customers** | Active (`Stayed/Joined`) Month-to-Month + Fiber Optic + No Security + No Support (**$34,160.45 MRR / $409.9K ARR**) |
| **Best Churn Model (Calibrated XGBoost)** | **0.8931 Test ROC-AUC** | Test Accuracy **85.02%**, Precision **80.59%**, PR-AUC **0.8216**, Brier **0.1099** (`0.9040` CV ROC-AUC) |
| **ROI-Calibrated Targeting (`Thr = 0.20`)** | **86.74% Test Recall** | Raises 6-month test-cohort net retention value to **$28,086.18** (`+$5,003.64` vs. `0.50` cutoff) |
| **Active Watchlist (Critical + High Risk)** | **357 customers** | `84` Critical (`>=70%`) + `273` High (`50–69%`) representing **$24,416.50/mo** MRR (`$91,883.89` 6M expected risk) |

---

## Interactive Power BI Dashboard

![Power BI Churn Analytics Dashboard](dashboards/churn_dashboard_preview.png)

> All headline KPIs (`6,418` Total Customers, `411` New Joiners, `1,732` Total Churn, `27.0%` Churn Rate) and dimensional splits—including `Age_Group` (`20–34`: `23.5%`, `35–49`: `24.0%`, `>=50`: `31.0%`) and `Tenure_Group` (`26.1%–27.5%`)—are independently verified by [`sql/02_churn_kpi_and_segmentation.sql`](sql/02_churn_kpi_and_segmentation.sql) and [`tests/test_sql_kpis.py`](tests/test_sql_kpis.py). See [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md) for DAX measures and visual v2 UX review notes.

---

## Project Architecture & Workflow

```
data/raw/customer_churn_dataset.csv (6,418 rows x 32 cols)
   │
   ▼  src/data_cleaning.py
   ├── Schema & accounting identity checks (Total_Revenue diff = 0.0 / < 1e-6)
   ├── Conditional service imputation ('No Service' / 'No Deal')
   ├── Billing anomaly isolation (107 negative Monthly_Charge rows flagged)
   ├── Diagnostic Implied_Billing_Months = Total_Charges / Monthly_Charge_Clean
   └── Outputs: data/processed/churn_cleaned.csv + churn_analytics.db
         │
         ├──► sql/01_data_quality_audit.sql & 02_churn_kpi_and_segmentation.sql
         │       └── CTEs + Window Functions reconciling Power BI KPIs
         │
         ├──► src/kpi_analysis.py & notebooks/01_exploratory_data_analysis.ipynb
         │       └── Chi-square + Cramér's V effect sizes, revenue exposure & charts
         │
         └──► src/train_model.py & src/predict.py & notebooks/02_churn_prediction_modeling.ipynb
                 ├── Calibrated Mature Pipeline (Stayed) + Structural Onboarding Pipeline (Joined)
                 ├── ROI-optimal threshold tuning (0.20) & 3x4 sensitivity matrix
                 └── Scored active watchlist: reports/active_customer_risk_scores.csv
```

---

## Key Analytical Findings (Data-Backed)

### 1. Structural Churn Drivers (Cramér's V Effect Size, `n = 6,007` Mature Accounts)
![Churn Driver Effect Sizes](reports/figures/01_churn_driver_effect_sizes.png)

1. **Contract Commitment is the #1 Driver (Cramér's V = `0.5095`, $p < 10^{-300}$):**
   - `Month-to-Month` accounts churn at **46.53%** (`1,529 / 3,286`), accounting for **88.28% of all churn** (`$109,539.45/mo` lost MRR), compared to `One Year` (**11.04%**) and `Two Year` (**2.73%**).
2. **Protection & Support Add-Ons Cut Churn by ~65% (Cramér's V = `0.3635` & `0.3566`):**
   - Internet subscribers without `Online_Security` churn at **42.35%** vs. **14.58%** with it. Similarly, customers without `Premium_Support` churn at **42.15%** vs. **15.41%** with it.
3. **Fiber Optic & `Deal 5` Contract Confounding:**
   - `Fiber Optic` users churn at **41.10%** (`1,136` churns, **65.59%** of total churn; `$98,852.45/mo` lost MRR) vs. `DSL` (**19.37%**) and `Cable` (**25.72%**).
   - `Value_Deal = 'Deal 5'` exhibits a **53.79%** churn rate (`397 / 738`), driven largely by contract mix: **90.0%** of `Deal 5` accounts (`664 / 738`) are `Month-to-Month` (including `143` new `Joined` accounts), whereas `Deal 1` is **78.3%** `Two Year` (`7.46%` churn).
4. **Payment Friction, Age & Regional Hotspots:**
   - `Mailed Check` (**37.82%**) and `Bank Withdrawal` (**34.43%**) churn at >2.3x the rate of `Credit Card` auto-pay (**14.80%**).
   - Customers aged **`>=50`** (`n = 2,838`) churn at **31.04%** vs. **23.54%–24.02%** for ages `20–49`.
   - Among states with `n >= 30`, `Jammu & Kashmir` (**57.19%**, `183 / 320`), `Assam` (**38.13%**), and `Jharkhand` (**34.51%**) show severe localized attrition.
5. **Dataset Nuances & Myth-Busting:**
   - **Synthetic `Tenure_in_Months` vs. Actual Billed Tenure:** `Tenure_in_Months` (1–36) is nearly uniform across `Stayed`, `Churned`, and `Joined` (`26.08%–27.50%` churn, Cramér's V = `0.000`, $p = 0.909$). However, `Implied_Billing_Months = Total_Charges / Monthly_Charge_Clean` reveals true cumulative tenure separation: median **`42.55`** billed months (`Stayed`), **`9.83`** (`Churned`), and **`1.00`** (`Joined`).
   - **Gender Share vs. Rate:** Females represent **64.15%** of total churn volume solely because they are **63.07%** of the base; true churn rates are nearly identical (**27.45%** Female vs. **26.20%** Male, $p = 0.218$).

![Contract and Security Churn](reports/figures/02_contract_and_security_churn.png)

---

## Predictive Modeling, Calibration & Retention ROI

### Dual-Cohort Leak-Free Architecture
- **Mature Base Pipeline (`Stayed` scoring):** Trained on `6,007` mature accounts (`4,805` train / `1,202` test) with 5-fold sigmoid calibration (`CalibratedClassifierCV`) to remove `scale_pos_weight` probability inflation (reducing test Brier score from `0.1241` to **`0.1099`**).
- **Onboarding Structural Pipeline (`Joined` scoring):** Because newly acquired `Joined` accounts (`n = 411`, median `Total_Charges` = `$68.90`) have only ~1 month of cumulative billing, scoring them with cumulative `Total_Charges` causes false critical alerts (`89.8%` flagged Critical before remediation). A companion calibrated pipeline excluding cumulative billing totals (`Test ROC-AUC = 0.8780`, `Brier = 0.1216`) scores `Joined` accounts cleanly on contract, pricing, and service-adoption risk.

### 5-Fold Stratified CV & Held-Out Test Benchmark (`n = 1,202`)

| Model | CV ROC-AUC | CV PR-AUC | Test Accuracy (`0.50`) | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated XGBoost (Selected)** | **0.9040** *(base)* | **0.8389** *(base)* | **85.02%** | **80.59%** | 63.40% | 70.97% | **0.8931** | **0.8216** | **0.1099** |
| **Onboarding Structural XGBoost** | — | — | 83.44% | 73.57% | 66.57% | 69.89% | 0.8780 | 0.7735 | 0.1216 |
| **HistGradientBoosting (Base)** | 0.9021 | 0.8344 | 81.61% | 65.44% | 76.95% | 70.73% | 0.8892 | 0.8152 | 0.1239 |
| **Random Forest (Base)** | 0.9014 | 0.8254 | 81.86% | 65.39% | 78.96% | **71.54%** | 0.8906 | 0.8075 | 0.1273 |
| **Logistic Regression (Base)** | 0.8836 | 0.7605 | 78.12% | 58.79% | **80.98%** | 68.12% | 0.8728 | 0.7579 | 0.1461 |

### ROI-Calibrated Threshold (`0.20`) & Sensitivity Matrix
Assuming `$25` outreach cost, `30%` save rate, and a `6-month` retained horizon, optimizing on calibrated OOF CV probabilities selects **`0.20`** (`86.74%` test recall, **`$28,086.18`** expected test-cohort net retention value vs. `$23,082.54` at `0.50`).

| Offer Cost \ Save Rate | `15%` Save Rate | `25%` Save Rate | `30%` Save Rate (Base) | `40%` Save Rate |
| :---: | :---: | :---: | :---: | :---: |
| **$15 / customer** | `$12,708.09` | `$26,520.15` | `$33,426.18` | `$47,238.24` |
| **$25 / customer** | `$7,368.09` | `$21,180.15` | **`$28,086.18`** | `$41,898.24` |
| **$40 / customer** | `-$641.91` | `$13,170.15` | `$20,076.18` | `$33,888.24` |

![Confusion Matrix and ROI Curve](reports/figures/07_confusion_matrix_and_threshold_roi.png)

---

## Business Recommendations

1. **Contract Migration Campaign (`Month-to-Month` → Annual):** Target the **410 active Month-to-Month Fiber Optic customers** lacking `Online_Security` and `Premium_Support` (`$34,160.45/mo` MRR at risk) with 12-month lock-in incentives.
2. **Bundle Protection Add-Ons into High-Risk Tiers:** Prioritize the **`357` active Critical/High-risk accounts** (`189` `Stayed` + `168` `Joined`; `$24,416.50/mo` MRR) with a 90-day complimentary `Online_Security` + `Premium_Support` bundle.
3. **Auto-Pay Migration (`Mailed Check` / `Bank Withdrawal` → `Credit Card`):** Incentivize `Credit Card` autopay adoption (churn `14.80%` vs. `34.43%–37.82%`) with a one-time `$10` bill credit.
4. **Regional Network & Support Audit (`Jammu & Kashmir` at 57.19% Churn):** Focus device-offer competitiveness and support QA coaching in `Jammu & Kashmir`, `Assam`, and `Jharkhand`.

---

## Repository Structure

```text
Churn-Analytics/
├── .github/workflows/ci.yml               # Automated GitHub Actions QA workflow
├── dashboards/
│   ├── Churn_Analytics_Dashboard.pbix     # Interactive Power BI report
│   └── churn_dashboard_preview.png        # Exported dashboard snapshot
├── data/
│   ├── raw/customer_churn_dataset.csv     # Immutable raw dataset (6,418 x 32)
│   └── processed/                         # Cleaned CSV & SQLite analytics DB
├── docs/
│   ├── AUDIT_AND_IMPROVEMENT_REPORT.md    # Senior BA/QA audit log & fixes
│   ├── BRD_AND_DATA_DICTIONARY.md         # Business requirements & 38-field dictionary
│   └── POWER_BI_NOTES.md                  # DAX measures & BI UX review
├── models/
│   ├── churn_model_pipeline.joblib        # Dual-cohort calibrated XGBoost bundle
│   └── model_metrics.json                 # CV benchmark, test metrics & sensitivity table
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb # Executed BA & statistical EDA notebook
│   └── 02_churn_prediction_modeling.ipynb # Executed ML benchmark & scoring notebook
├── reports/
│   ├── figures/                           # 8 publication-ready charts
│   ├── kpi_summary.json                   # Reconciled KPI & driver JSON
│   └── active_customer_risk_scores.csv    # Dual-cohort active watchlist (n = 4,686)
├── sql/
│   ├── 01_data_quality_audit.sql          # Schema, anomaly & accounting identity SQL
│   └── 02_churn_kpi_and_segmentation.sql  # CTE & window-function KPI reconciliation SQL
├── src/
│   ├── config.py                          # Paths & retention economics constants
│   ├── data_cleaning.py                   # Validation, imputation & SQLite load
│   ├── sql_runner.py                      # Executes SQL scripts against SQLite DB
│   ├── kpi_analysis.py                    # Statistical tests, KPIs & EDA charts
│   ├── train_model.py                     # Calibrated CV training & ROI threshold tuning
│   └── predict.py                         # Dual-cohort active customer risk scoring CLI
├── tests/
│   ├── test_data_quality.py               # Schema & cleaning invariant tests
│   ├── test_sql_kpis.py                   # SQL-to-Power BI reconciliation tests
│   └── test_pipeline.py                   # Dual-cohort inference & quality gate tests
├── .gitignore
├── LICENSE
└── requirements.txt
```

---

## Quickstart & Reproducibility

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python -m src.data_cleaning
python -m src.sql_runner
python -m src.kpi_analysis
python -m src.train_model
python -m src.predict
pytest -v
```
