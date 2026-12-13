# Power BI Dashboard Documentation & UX Audit

## 1. Overview
The interactive Power BI report ([Churn_Analytics_Dashboard.pbix](../dashboards/Churn_Analytics_Dashboard.pbix)) provides an executive single-page **Churn Analysis — Summary** view backed by the 6,418-customer telecom dataset.

![Power BI Dashboard Preview](../dashboards/churn_dashboard_preview.png)

## 2. Reconciled Dashboard Metrics
All headline KPIs in the Power BI dashboard have been independently verified against SQL (`sql/02_churn_kpi_and_segmentation.sql`) and Python (`src/kpi_analysis.py`):

| KPI / Visual | Dashboard Value | SQL / Python Verified Value | Notes |
| :--- | :---: | :---: | :--- |
| **Total Customers** | `6,418` | `6,418` | Exact match |
| **New Joiners** | `411` | `411` | `Customer_Status = 'Joined'` (6.40%) |
| **Total Churn** | `1,732` | `1,732` | `Customer_Status = 'Churned'` |
| **Churn Rate** | `27.0%` | `26.99%` | `1,732 / 6,418` |
| **Contract — Month-to-Month** | `46.5%` | `46.53%` | 1,529 of 1,732 total churns (88.3% of churn) |
| **Contract — One Year** | `11.0%` | `11.04%` | 156 churns |
| **Contract — Two Year** | `2.7%` | `2.73%` | 47 churns |
| **Age Group — 20–34 / 35–49 / >=50** | `23.5%` / `24.0%` / `31.0%` | `23.54%` / `24.02%` / `31.04%` | Exact `<35`, `<50`, `>=50` Power BI boundary match |
| **Top Churn State (Jammu & Kashmir)** | `57.2%` | `57.19%` | 183 churned out of 320 customers |
| **Payment — Mailed Check / Bank Withdrawal** | `37.8%` / `34.4%` | `37.82%` / `34.43%` | Credit Card is lowest at `14.80%` |
| **Gender Share of Churned** | `64.15%` F / `35.85%` M | `64.15%` F / `35.85%` M | *Note*: Reflects share of churned volume; churn *rate* is ~27.5% F vs 26.2% M |

---

## 3. Suggested Core DAX Measures
```dax
Total Customers = COUNTROWS(churn_data)

Total Churn = CALCULATE(COUNTROWS(churn_data), churn_data[Customer_Status] = "Churned")

New Joiners = CALCULATE(COUNTROWS(churn_data), churn_data[Customer_Status] = "Joined")

Churn Rate % = DIVIDE([Total Churn], [Total Customers], 0)

Churned MRR =
CALCULATE(
    SUMX(
        churn_data,
        IF(churn_data[Monthly_Charge] > 0, churn_data[Monthly_Charge], 0)
    ),
    churn_data[Customer_Status] = "Churned"
)
```

---

## 4. QA & BI Design Review (Recommended v2 Enhancements)
During the portfolio QA review of `churn_dashboard_preview.png`, the following visual improvements were identified for a future `.pbix` iteration:
1. **Tenure Axis Truncation**: The *Total Customers and Churn Rate by Tenure_Grp* line chart uses a `26%–28%` y-axis range, visually exaggerating a flat `26.1%–27.5%` trend. Anchoring the secondary y-axis at `0%` prevents misinterpretation.
2. **Services Matrix Horizontal Scroll**: The bottom-right *Services* matrix has horizontal overflow (`No` / `Yes` columns clipped). Widening or splitting into a dedicated *Service Add-on Impact* bar chart improves executive readability.
3. **Gender Donut Ambiguity**: Displaying *Total Churn by Gender* (`64.15%` Female) without showing the base population split (`63.1%` Female) can mislead viewers into thinking female customers churn at twice the rate of males (actual rates: `27.45%` vs `26.20%`). Switching to a side-by-side **Churn Rate % by Gender** bar chart removes this bias.
4. **Stray `0` in Churn by Category**: Filtering out blank/null `Churn_Category` values (`Customer_Status = 'Churned'`) removes the empty `0` row at the bottom of the category chart.
5. **Screenshot Capture**: Exporting via *View → Full Screen* (or Power BI Service PDF/PNG export) removes the Power BI Desktop left navigation rail.
