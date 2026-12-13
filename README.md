# Customer Churn Analytics & Retention ROI — End-to-End SQL, Python, ML & Power BI

[![QA Checks](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/SatyaxLac/Churn-Analytics/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQLite / ANSI SQL](https://img.shields.io/badge/SQL-Audit%20%26%20KPIs-003B57?logo=sqlite&logoColor=white)](sql/)
[![scikit-learn & XGBoost](https://img.shields.io/badge/ML-Calibrated%20XGBoost-F7931E)](src/train_model.py)
[![Power BI](https://img.shields.io/badge/BI-Power%20BI-F2C811?logo=powerbi&logoColor=black)](dashboards/Churn_Analytics_Dashboard.pbix)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Business Analytics, Data Engineering, and Predictive Modeling** case study analyzing **6,418 telecom customer accounts** to diagnose recurring revenue attrition, isolate statistically verified churn drivers, calibrate dual-cohort predictive risk scoring, and prioritize active accounts for retention outreach.

---

## 1. Business Problem & Background
In subscription telecom, voluntary customer attrition erodes recurring monthly revenue (MRR) and forces higher customer acquisition spending to replace lost accounts. Across this **6,418-customer portfolio**, **1,732 customers (`26.99%`)** have churned, representing **`$126,752.10` in lost Monthly Recurring Revenue** (**`$1,521,025.20` annualized**) and **`$3,411,960.58` in historical total revenue** from churned accounts. Moreover, churned accounts paid a higher average monthly charge (**`$74.34/mo`**) than retained customers (**`$63.03/mo`**), meaning attrition disproportionately affects higher-ARPU subscribers, with **`43.94%`** of churn (`761` accounts) attributed to competitor offers, devices, or data speeds.

### Project Objectives
1. **Single Source of Truth:** Reconcile customer counts, churn rates, and MRR exposure across raw data, SQLite SQL queries, Python analytics, and Power BI.
2. **Causal & Statistical Prioritization:** Separate true structural churn drivers (via Chi-square and bias-corrected Cramér's V) from volume-share illusions (e.g., Gender) and data quirks (e.g., synthetic tenure).
3. **Calibrated Predictive Targeting:** Build leak-free, calibrated churn classifiers tailored separately to mature (`Stayed`) and newly acquired (`Joined`) accounts.
4. **ROI-Grounded Actionability:** Translate churn probabilities into a prioritized active customer watchlist tied to explicit retention-economics assumptions and sensitivity bounds.

### Target Stakeholders & Illustrative Use Cases
> *Note: Because this portfolio project uses a public static telecom dataset rather than an active client SOW, the stakeholder mapping below represents the intended enterprise audience and decision workflows supported by these deliverables.*

| Target Business Function | Decision Need | Supporting Artifact |
| :--- | :--- | :--- |
| **Retention / CRM Marketing** | Prioritize active high-risk customers and size outreach offer budgets | [`reports/active_customer_risk_scores.csv`](reports/active_customer_risk_scores.csv) + ROI Sensitivity Table |
| **Product & Pricing Strategy** | Address Month-to-Month fragility, Fiber Optic attrition, and `Deal 5` rollover | [`reports/kpi_summary.json`](reports/kpi_summary.json) + Churn Driver Rankings |
| **Regional Commercial Ops** | Counter competitor poaching in outlier geographies (e.g., Jammu & Kashmir) | [`sql/02_churn_kpi_and_segmentation.sql`](sql/02_churn_kpi_and_segmentation.sql) |
| **Executive Leadership / BI** | Monitor headline retention health, MRR at risk, and segment trends | [`dashboards/Churn_Analytics_Dashboard.pbix`](dashboards/Churn_Analytics_Dashboard.pbix) |

### Key Business Questions Answered
1. **How much recurring revenue is currently lost and actively exposed?** (`$126,752.10/mo` churned MRR; `$282,362.00/mo` active MRR with `$24,416.50/mo` in Critical/High tiers).
2. **Which levers truly separate churned from retained customers, vs. misleading surface patterns?** (`Contract` V=`0.5095` and `Online_Security` V=`0.3635` vs. `Tenure_Group` V=`0.000` and `Gender` V=`0.0093`).
3. **Why do `Fiber Optic` (`41.10%`) and `Deal 5` (`53.79%`) exhibit elevated churn?** (Fiber accounts for `65.59%` of all churn; `90.0%` of `Deal 5` accounts are on `Month-to-Month` contracts).
4. **Why is churn concentrated in specific states such as Jammu & Kashmir (`57.19%`)?** (`72.68%` of churned J&K customers cited `"Competitor made better offer"`).
5. **At what probability threshold does proactive retention outreach maximize net value?** (Calibrated threshold `0.20` under base assumptions, tested across a `$15–$40` cost × `15%–40%` save-rate matrix).

---

## 2. Executive KPIs & Performance Metrics

| Category | Metric | Observed Value | Reconciliation / Scope |
| :--- | :--- | :---: | :--- |
| **Customer Base** | Total Customers | **6,418** | `4,275` Stayed (`66.61%`) · `1,732` Churned (`26.99%`) · `411` Joined (`6.40%`) |
| **Retention Rate** | Overall / Mature Churn Rate | **26.99% / 28.83%** | `26.99%` across all `6,418` (matches Power BI `27.0%`); `28.83%` on mature `6,007` |
| **Revenue Exposure** | Churned MRR (Clean Basis) | **$126,752.10 / mo** | `$1,521,025.20` annualized (excludes `107` negative `Monthly_Charge` anomalies) |
| **ARPU Gap** | Avg Monthly Charge (`Churned` vs. `Stayed`) | **$74.34 vs. $63.03** | `+$11.31/mo` higher spend among churned accounts (`Joined` avg: `$43.38`) |
| **Active Exposure** | Rule-Based High-Risk Active Cohort | **410 accounts** | Active + Month-to-Month + Fiber + No Security + No Support (**`$34,160.45/mo`** MRR) |
| **ML Discrimination** | Calibrated XGBoost (`n = 1,202` Test) | **0.8931 ROC-AUC** | PR-AUC **`0.8216`**, Accuracy **`85.02%`**, Precision **`80.59%`**, Brier **`0.1099`** |
| **Onboarding Model** | Structural XGBoost (`Joined`, `n = 411`) | **0.8780 ROC-AUC** | Excludes cumulative spend totals (`Brier = 0.1216`) to prevent new-joiner bias |
| **Active Watchlist** | Critical (`>=70%`) + High (`50–69%`) | **357 accounts** | `84` Critical + `273` High = **`$24,416.50/mo` MRR** (`$91,883.89` 6M expected risk) |

---

## 3. Data Sources, Quality Audit & Limitations
- **Source Dataset:** [`data/raw/customer_churn_dataset.csv`](data/raw/customer_churn_dataset.csv) (`6,418` telecom customer records × `32` attributes across `22` Indian states/UTs).
- **Verified Data Quality Findings:**
  - `0` duplicate rows and `0` duplicate `Customer_ID`s; exact accounting identity (`Total_Revenue = Total_Charges - Total_Refunds + Extra_Data + Long_Distance`, `max diff = 1.82e-12`).
  - Conditional missingness (`622` `Multiple_Lines` where `Phone_Service = 'No'`; `1,390` across 9 internet add-ons where `Internet_Service = 'No'`) imputed deterministically as `'No Service'`.
  - **`107` Negative `Monthly_Charge` Anomalies (`-$10.00` to `-$1.00`):** Preserved in raw data, flagged via `Is_Negative_Monthly_Charge`, and isolated from clean MRR/ARPU calculations (`Monthly_Charge_Clean`).
- **Key Dataset Limitations:**
  - **Cross-Sectional Snapshot:** No event timestamps, churn dates, or cohort start dates exist; time-to-churn survival modeling is not possible from this file alone.
  - **Decoupled Synthetic `Tenure_in_Months`:** `Tenure_in_Months` (`1–36`) is uniformly distributed across `Joined`, `Churned`, and `Stayed`, whereas `Implied_Billing_Months = Total_Charges / Monthly_Charge_Clean` shows true cumulative billing history (`Joined` median `1.00`, `Churned` `9.83`, `Stayed` `42.55`).
  - **Missing Commercial Unit Economics:** The dataset contains gross charges/revenue but no gross margin %, customer acquisition cost (CAC), or historical retention-campaign A/B outcomes.

---

## 4. Analysis Methodology & Power BI Dashboard

![Power BI Churn Analytics Dashboard](dashboards/churn_dashboard_preview.png)

> All SQL KPIs reconcile with Power BI (`6,418` Total, `411` New Joiners, `1,732` Churned, `27.0%` Churn Rate, plus `Age_Group` splits `23.5% / 24.0% / 31.0%`). Visual layout critique for a v2 `.pbix` refresh (zero-anchoring the Tenure axis, removing the stray `0` category, widening the Services matrix) is documented in [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md).

```text
Raw CSV (6,418 x 32)
  └─► src/data_cleaning.py ──► SQLite DB + Cleaned CSV (schema checks, conditional imputation, anomaly flags)
        ├─► sql/01_data_quality_audit.sql & 02_churn_kpi_and_segmentation.sql (CTEs + window reconciliations)
        ├─► src/kpi_analysis.py & notebooks/01_exploratory_data_analysis.ipynb (Chi-square, Cramér's V, MRR)
        └─► src/train_model.py & src/predict.py & notebooks/02_churn_prediction_modeling.ipynb
              ├─► Calibrated Mature Pipeline (Stayed, n=4,275) + Onboarding Structural Pipeline (Joined, n=411)
              └─► OOF ROI threshold optimization (0.20) + 3x4 sensitivity grid + scored watchlist
```

---

## 5. Observed Analytical Findings (Facts Only)

![Churn Driver Effect Sizes](reports/figures/01_churn_driver_effect_sizes.png)

1. **Contract Structure Dominates Churn (`Cramér's V = 0.5095`, $p < 10^{-300}$):** `Month-to-Month` customers (`n = 3,286`) churn at **`46.53%`** (`1,529` churned, **`88.28%` of all churn** and **`$109,539.45/mo`** lost MRR), vs. `One Year` (**`11.04%`**) and `Two Year` (**`2.73%`**).
2. **Security & Support Add-Ons Strongly Correlate with Retention:** Among internet subscribers, `Online_Security = 'No'` churns at **`42.35%`** vs. **`14.58%`** for `'Yes'` (`V = 0.3635`); `Premium_Support = 'No'` churns at **`42.15%`** vs. **`15.41%`** for `'Yes'` (`V = 0.3566`).
3. **Fiber Optic Concentrates High-ARPU Loss:** `Fiber Optic` subscribers (`n = 2,764`) churn at **`41.10%`** (`1,136` churned = **`65.59%` of total churn** and **`$98,852.45/mo`** MRR) vs. `Cable` (**`25.72%`**) and `DSL` (**`19.37%`**).
4. **Promotional `Deal 5` Is Confounded by Contract Mix:** `Deal 5` (`n = 738`) has a **`53.79%`** churn rate (`397` churned), compared to `Deal 1` (**`7.46%`**). However, **`90.0%` (`664 / 738`)** of `Deal 5` accounts are on `Month-to-Month` contracts (plus `143` new `Joined` accounts), whereas `Deal 1` is **`78.3%`** `Two Year`.
5. **Payment Friction, Age & Localized Competitive Poaching:**
   - `Mailed Check` (**`37.82%`**) and `Bank Withdrawal` (**`34.43%`**) churn at >2.3x the rate of `Credit Card` (**`14.80%`**).
   - Customers aged **`>=50`** (`n = 2,838`) churn at **`31.04%`** vs. **`23.54%–24.02%`** for ages `20–49`.
   - `Jammu & Kashmir` has the highest state churn rate at **`57.19%`** (`183 / 320`, `n >= 30` filter), where **`77.05%` (`141 / 183`)** of churn falls under `Competitor` and **`72.68%` (`133 / 183`)** specifically cites `"Competitor made better offer"`.
6. **Active Watchlist Concentration:** Across the **`357`** active `Critical` (`84`) and `High` (`273`) risk accounts (`$24,416.50/mo` MRR), **`99.4%` (`355 / 357`)** are `Month-to-Month`, **`82.4%` (`294 / 357`)** lack `Online_Security`, **`78.2%` (`279 / 357`)** do not use `Credit Card` autopay, and **`63.0%` (`225 / 357`)** are on `Fiber Optic`.
7. **Debunked Myths:** `Tenure_Group` churn is flat (`26.08%–27.50%`, `V = 0.000`, $p = 0.909$) and `Gender` churn rates are statistically indistinguishable (`27.45%` Female vs. `26.20%` Male, $p = 0.218$; Female accounts appear as `64.15%` of churn volume solely because they are `63.07%` of the base).

![Contract and Security Churn](reports/figures/02_contract_and_security_churn.png)

---

## 6. Predictive Modeling, Explicit Assumptions & Expected Impact Bounds

### Model Benchmark (`n = 6,007` Mature Accounts, `80/20` Stratified Split)

| Model | CV ROC-AUC | CV PR-AUC | Test Acc (`0.50`) | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated XGBoost (Selected)** | **0.9040** *(base)* | **0.8389** *(base)* | **85.02%** | **80.59%** | 63.40% | 70.97% | **0.8931** | **0.8216** | **0.1099** |
| **Onboarding Structural XGBoost (`Joined`)** | — | — | 83.44% | 73.57% | 66.57% | 69.89% | 0.8780 | 0.7735 | 0.1216 |
| **HistGradientBoosting (Base)** | 0.9021 | 0.8344 | 81.61% | 65.44% | 76.95% | 70.73% | 0.8892 | 0.8152 | 0.1239 |
| **Random Forest (Base)** | 0.9014 | 0.8254 | 81.86% | 65.39% | 78.96% | **71.54%** | 0.8906 | 0.8075 | 0.1273 |
| **Logistic Regression (Base)** | 0.8836 | 0.7605 | 78.12% | 58.79% | **80.98%** | 68.12% | 0.8728 | 0.7579 | 0.1461 |

### Scenario Modeling: Findings vs. Assumptions
- **Observed Model Performance (`Thr = 0.20` on `n = 1,202` Test Set):** Captures **`86.74%`** of true churners (`301 / 347`, Precision `56.37%`).
- **Explicit Analytical Assumptions (Not Observed Campaign Results):** Because historical campaign costs, gross margins, and save rates are absent from the dataset, ROI estimates use an illustrative 6-month scenario baseline of **`$25` outreach cost/targeted customer**, **`30%` incremental save rate** among true churners, and **`6` retained billing months**.
- **Conditional Expected Net Retention Value (`n = 1,202` Test Cohort):** **`$28,086.18`** at threshold `0.20` (vs. `$23,082.54` at `0.50`), tested across a 12-cell sensitivity grid (`-$641.91` at `$40` cost & `15%` save rate up to `+$47,238.24` at `$15` cost & `40%` save rate):

| Offer Cost \ Save Rate | `15%` Save Rate | `25%` Save Rate | `30%` Save Rate (Base) | `40%` Save Rate |
| :---: | :---: | :---: | :---: | :---: |
| **$15 / customer** | `$12,708.09` | `$26,520.15` | `$33,426.18` | `$47,238.24` |
| **$25 / customer** | `$7,368.09` | `$21,180.15` | **`$28,086.18`** | `$41,898.24` |
| **$40 / customer** | `-$641.91` | `$13,170.15` | `$20,076.18` | `$33,888.24` |

![Confusion Matrix and ROI Curve](reports/figures/07_confusion_matrix_and_threshold_roi.png)

---

## 7. Data-Driven Business Recommendations

| Priority | Observed Trigger (Verified Data) | Proposed Action | Target Segment & Measurable Pilot KPI |
| :---: | :--- | :--- | :--- |
| **1. Contract Migration** | `Month-to-Month` drives `88.28%` of churn (`46.53%` rate); `99.4%` (`355/357`) of Critical/High active watchlist accounts are Month-to-Month. | Launch a targeted annual-contract upgrade offer (step-down rate or 1-month loyalty credit on 12-month lock-in). | **410** active M2M Fiber accounts lacking Security/Support (`$34,160.45/mo` MRR); measure 90-day contract conversion & churn delta vs. holdout. |
| **2. Security & Support Bundling** | `Online_Security = 'No'` (`42.35%`) & `Premium_Support = 'No'` (`42.15%`) churn ~2.8x higher than `'Yes'` (`14.58%` / `15.41%`); `82.4%` of Critical/High watchlist lack Security. | Bundle a 90-day complimentary `Online_Security` + `Premium_Support` trial for high-risk `Fiber Optic` accounts (`225` in Critical/High). | **357** Critical/High watchlist accounts (`$24,416.50/mo` MRR); track add-on activation rate and post-trial retention. |
| **3. Regional Competitive Defense** | `Jammu & Kashmir` churn is `57.19%`, with `72.68%` (`133/183`) specifically citing `"Competitor made better offer"` (not price/network dissatisfaction). | Deploy localized competitive offer-matching / device retention bundles in J&K (`Assam` `38.13%`, `Jharkhand` `34.51%` secondary). | Active Month-to-Month accounts in top 3 states; measure win-back / save rate against regional baseline. |
| **4. Autopay & `Deal 5` Onboarding** | `Bank Withdrawal` (`34.43%`) & `Mailed Check` (`37.82%`) churn >2.3x `Credit Card` (`14.80%`); `78.2%` of Critical/High watchlist are off Credit Card; `Deal 5` has `160` `Joined` accounts. | Offer a one-time `$10` bill credit to switch `Bank Withdrawal` / `Mailed Check` users to `Credit Card` autopay and trigger Day-30 onboarding check-ins on `Deal 5` joiners. | **279** non-CC Critical/High accounts + **160** `Deal 5` joiners; track autopay enrollment and Day-90 retention. |

---

## 8. Limitations & Future Improvement Opportunities
1. **Experimental Validation (A/B Holdout Pilot):** Observational associations (e.g., `Online_Security` retention lift) may reflect self-selection rather than pure causation; run randomized holdout pilots (`80/20` treatment vs. control) to measure true **uplift** and validate the assumed `30%` save rate.
2. **Time-to-Churn & Longitudinal Tracking:** Replacing the static cross-sectional export with monthly account snapshots enables survival analysis (Cox / hazard models), lag features, and post-campaign tracking.
3. **Unit Economics Integration:** Incorporating gross margin % and real CAC per channel will convert gross MRR-at-risk into true contribution-margin CLV optimization.
4. **Power BI v2 Visual Refresh:** Applying the fixes documented in [`docs/POWER_BI_NOTES.md`](docs/POWER_BI_NOTES.md) inside Power BI Desktop (zero-anchored Tenure axis, wider Services visual, filtered `Churn_Category`, full-screen export).

---

## 9. Repository Structure & Quickstart

```text
Churn-Analytics/
├── .github/workflows/ci.yml               # Automated GitHub Actions QA workflow
├── dashboards/                            # Power BI .pbix & dashboard snapshot
├── data/                                  # Immutable raw CSV & cleaned CSV/SQLite DB
├── docs/                                  # Audit Report, BRD & Data Dictionary, Power BI Notes
├── models/                                # Calibrated dual-cohort XGBoost bundle & metrics JSON
├── notebooks/                             # Executed EDA & Predictive Modeling notebooks
├── reports/                               # KPI summary JSON, 8 figures & scored watchlist CSV
├── sql/                                   # Data quality audit & CTE/window KPI SQL scripts
├── src/                                   # Modular cleaning, SQL, KPI, training & scoring package
├── tests/                                 # 7 automated pytest data, SQL & ML quality-gate tests
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data_cleaning && python -m src.sql_runner && python -m src.kpi_analysis
python -m src.train_model && python -m src.predict && pytest -v
```
