# Customer Churn Analytics & Retention ROI — End-to-End SQL, Python, ML & Power BI

[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite / ANSI SQL](https://img.shields.io/badge/SQL-Audit%20%26%20KPIs-003B57?logo=sqlite&logoColor=white)](sql/)
[![scikit-learn & XGBoost](https://img.shields.io/badge/ML-XGBoost%20%7C%20sklearn-F7931E)](src/train_model.py)
[![Power BI](https://img.shields.io/badge/BI-Power%20BI-F2C811?logo=powerbi&logoColor=black)](dashboards/Churn_Analytics_Dashboard.pbix)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Business Analytics, Data Engineering, and Predictive Modeling** solution analyzing **6,418 telecom customer accounts** to quantify churn revenue exposure, isolate statistically significant attrition drivers, predict customer churn without data leakage, and prioritize active high-risk customers for ROI-positive retention campaigns.

---

## Executive Snapshot

| Metric | Verified Value | Business Context |
| :--- | :---: | :--- |
| **Total Customer Portfolio** | **6,418** | `4,275` Stayed (66.61%) · `1,732` Churned (26.99%) · `411` Joined (6.40%) |
| **Overall Churn Rate** | **26.99%** | Reconciles directly with Power BI (`27.0%`); mature-base rate (`Stayed + Churned`) is **28.83%** |
| **Churned Monthly Recurring Revenue** | **$126,752.10 / mo** | **$1,521,025.20 annualized MRR lost** (clean non-negative billing basis) |
| **Active High-Risk Cohort** | **410 customers** | Active (`Stayed/Joined`) Month-to-Month + Fiber Optic + No Security + No Support (**$34,160.45 MRR / $409.9K ARR**) |
| **Best Churn Model (XGBoost)** | **0.9040 CV ROC-AUC** | Test ROC-AUC **0.8897**, PR-AUC **0.8162**, Recall **88.76%** at ROI-optimal threshold (`0.25`) |
| **Active Watchlist (Critical + High Risk)** | **903 customers** | `541` Critical (`>=70%`) + `362` High (`50–69%`) representing **$57,810.40/mo** MRR (`$256.7K` 6M expected risk) |

---

## Interactive Power BI Dashboard

![Power BI Churn Analytics Dashboard](dashboards/churn_dashboard_preview.png)

> All headline KPIs (`6,418` Total Customers, `411` New Joiners, `1,732` Total Churn, `27.0%` Churn Rate) and dimensional splits are independently verified by [`sql/02_churn_kpi_and_segmentation.sql`](sql/02_churn_kpi_and_segmentation.sql) and [`tests/test_sql_kpis.py`](tests/test_sql_kpis.py). See [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md) for DAX measures and UX review notes.

---

## Project Architecture & Workflow

```
data/raw/customer_churn_dataset.csv (6,418 rows x 32 cols)
   │
   ▼  src/data_cleaning.py
   ├── Schema & accounting identity checks (Total_Revenue diff < 1e-6)
   ├── Conditional service imputation ('No Service' / 'No Deal')
   ├── Billing anomaly isolation (107 negative Monthly_Charge rows flagged)
   └── Outputs: data/processed/churn_cleaned.csv + churn_analytics.db
         │
         ├──► sql/01_data_quality_audit.sql & 02_churn_kpi_and_segmentation.sql
         │       └── Reconciles Power BI KPIs & surfaces active retention watchlist
         │
         ├──► src/kpi_analysis.py & notebooks/01_exploratory_data_analysis.ipynb
         │       └── Chi-square + Cramér's V effect sizes, revenue exposure & charts
         │
         └──► src/train_model.py & src/predict.py & notebooks/02_churn_prediction_modeling.ipynb
                 ├── Leak-free Pipeline + ColumnTransformer (5-Fold Stratified CV)
                 ├── ROI-optimal threshold tuning (0.25) & permutation importance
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
3. **Fiber Optic & Promotional `Deal 5` Friction:**
   - `Fiber Optic` users churn at **41.10%** (`1,136` churns, **65.59%** of total churn; `$98,852.45/mo` lost MRR) vs. `DSL` (**19.37%**) and `Cable` (**25.72%**).
   - `Value_Deal = 'Deal 5'` exhibits a **53.79%** churn rate (`397 / 738`), compared to `Deal 1` (**7.46%**) and `Deal 2` (**12.93%**).
4. **Payment Friction & Regional Hotspots:**
   - `Mailed Check` (**37.82%**) and `Bank Withdrawal` (**34.43%**) churn at >2.3x the rate of `Credit Card` auto-pay (**14.80%**).
   - Among states with `n >= 30`, `Jammu & Kashmir` (**57.19%**, `183 / 320`), `Assam` (**38.13%**), and `Jharkhand` (**34.51%**) show severe localized attrition.
5. **Two Classic Analytical Myths Disproved:**
   - **Tenure Myth:** Churn is flat across all tenure brackets (**26.08%–27.50%**, Cramér's V = `0.000`, $p = 0.909$), with `>= 24 Months` slightly highest at **27.50%**. Retention programs must target behavioral & contract triggers across all tenures, not only `< 12 Month` cohorts.
   - **Gender Share vs. Rate:** Females represent **64.15%** of total churn volume only because they are **63.07%** of the customer base; true churn rates are nearly identical (**27.45%** Female vs. **26.20%** Male, $p = 0.218$).

![Contract and Security Churn](reports/figures/02_contract_and_security_churn.png)

---

## Predictive Modeling & Retention ROI

### Leak-Free Pipeline Design
- **Training Cohort:** `6,007` mature accounts (`Stayed` vs. `Churned`; `80/20` stratified split = `4,805` train / `1,202` test). The `411` `Joined` accounts (avg `Total_Charges` = `$79.10`) are excluded from training to avoid immature outcome bias and scored out-of-sample.
- **Zero Leakage:** Excludes `Customer_ID`, `Customer_Status`, `Churn_Category`, `Churn_Reason`, and redundant linear-sum `Total_Revenue`. All imputation, scaling, and `OneHotEncoder(handle_unknown="ignore")` steps run strictly inside `scikit-learn` `Pipeline` folds.

### 5-Fold Stratified CV & Held-Out Test Benchmark (`n = 1,202`)

| Model | CV ROC-AUC | CV PR-AUC | Test Accuracy (`0.50`) | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.9040** | **0.8389** | 81.53% | 64.92% | 78.39% | 71.02% | 0.8897 | **0.8162** |
| **HistGradientBoosting** | 0.9021 | 0.8344 | 81.61% | 65.44% | 76.95% | 70.73% | 0.8892 | 0.8152 |
| **Random Forest** | 0.9014 | 0.8254 | **81.86%** | 65.39% | 78.96% | **71.54%** | **0.8906** | 0.8075 |
| **Logistic Regression** | 0.8836 | 0.7605 | 78.12% | 58.79% | 80.98% | 68.12% | 0.8728 | 0.7579 |

### ROI-Calibrated Decision Threshold (`0.25`)
Using conservative retention economics (`$25` outreach cost, `30%` save rate, `6-month` retained horizon) evaluated on out-of-fold CV probabilities:
- Lowering the decision threshold from `0.50` to **`0.25`** boosts test-set churn **Recall from 78.39% to 88.76%** (`308 / 347` churners captured) and increases expected net 6-month retention value on the test cohort from `$26,849.71` to **`$27,826.80`**.

![Confusion Matrix and ROI Curve](reports/figures/07_confusion_matrix_and_threshold_roi.png)

---

## Business Recommendations

1. **Contract Migration Campaign (`Month-to-Month` → Annual):** Offer step-up annual lock-in incentives (e.g., 1 month waived or device upgrade credit) specifically to the **410 active Month-to-Month Fiber Optic customers** lacking `Online_Security` and `Premium_Support` (`$34,160.45/mo` MRR at risk).
2. **Bundle Protection Add-Ons into Fiber Optic Tiers:** Since `Online_Security` and `Premium_Support` correlate with ~27 percentage point lower churn, bundle a 90-day complimentary security + priority support trial for `Critical` (`n = 541`) and `High` (`n = 362`) active watchlist accounts.
3. **Auto-Pay Migration (`Mailed Check` / `Bank Withdrawal` → `Credit Card`):** Incentivize `Credit Card` autopay adoption (churn `14.80%` vs. `34.43%–37.82%`) with a one-time `$10` bill credit.
4. **Regional Network & Support Audit (`Jammu & Kashmir` at 57.19% Churn):** Prioritize network reliability and support QA coaching in the top 3 high-churn states (`Jammu & Kashmir`, `Assam`, `Jharkhand`), directly addressing top exit reasons (`Competitor had better devices/offers` and `Attitude of support person`).

---

## Repository Structure

```text
Churn-Analytics/
├── dashboards/
│   ├── Churn_Analytics_Dashboard.pbix     # Interactive Power BI report
│   └── churn_dashboard_preview.png        # Exported dashboard snapshot
├── data/
│   ├── raw/customer_churn_dataset.csv     # Immutable raw dataset (6,418 x 32)
│   └── processed/                         # Cleaned CSV & SQLite analytics DB
├── docs/
│   ├── AUDIT_AND_IMPROVEMENT_REPORT.md    # Senior BA/QA audit log & fixes
│   ├── BRD_AND_DATA_DICTIONARY.md         # Business requirements & 37-field dictionary
│   └── POWER_BI_NOTES.md                  # DAX measures & BI UX review
├── models/
│   ├── churn_model_pipeline.joblib        # Persisted leak-free XGBoost pipeline
│   └── model_metrics.json                 # CV benchmark, test metrics & feature importance
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb # Executed BA & statistical EDA notebook
│   └── 02_churn_prediction_modeling.ipynb # Executed ML benchmark & scoring notebook
├── reports/
│   ├── figures/                           # 8 publication-ready charts
│   ├── kpi_summary.json                   # Reconciled KPI & driver JSON
│   └── active_customer_risk_scores.csv    # Scored risk watchlist (n = 4,686)
├── sql/
│   ├── 01_data_quality_audit.sql          # Schema, anomaly & accounting identity SQL
│   └── 02_churn_kpi_and_segmentation.sql  # KPI reconciliation & watchlist SQL
├── src/
│   ├── config.py                          # Paths & business assumptions
│   ├── data_cleaning.py                   # Validation, imputation & SQLite load
│   ├── sql_runner.py                      # Executes SQL scripts against SQLite DB
│   ├── kpi_analysis.py                    # Statistical tests, KPIs & EDA charts
│   ├── train_model.py                     # Leak-free CV training & ROI threshold tuning
│   └── predict.py                         # Active customer risk scoring CLI
├── tests/
│   ├── test_data_quality.py               # Schema & cleaning invariant tests
│   ├── test_sql_kpis.py                   # SQL-to-Power BI reconciliation tests
│   └── test_pipeline.py                   # ML inference & quality gate tests
├── .gitignore
├── LICENSE
└── requirements.txt
```

---

## Quickstart & Reproducibility

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run data cleaning & SQLite database creation
python -m src.data_cleaning

# 4. Run SQL audit & KPI segmentation scripts
python -m src.sql_runner

# 5. Generate KPI summary & EDA figures
python -m src.kpi_analysis

# 6. Train & benchmark leak-free ML pipeline + generate diagnostics
python -m src.train_model

# 7. Score active customers (Stayed + Joined) into risk tiers
python -m src.predict

# 8. Run automated QA test suite
pytest -v
```
