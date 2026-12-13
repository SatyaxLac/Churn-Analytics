"""Business Analyst KPI computation, statistical driver tests, and executive visuals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from src.config import FIGURES_DIR, KPI_SUMMARY_PATH, display_path
from src.data_cleaning import load_and_clean

sns.set_theme(style="whitegrid", palette="deep")


def cramers_v(ct: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V effect size for a contingency table."""
    chi2 = chi2_contingency(ct)[0]
    n = ct.sum().sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, n - 1))
    rcorr = r - ((r - 1) ** 2) / max(1, n - 1)
    kcorr = k - ((k - 1) ** 2) / max(1, n - 1)
    denom = min((kcorr - 1), (rcorr - 1))
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def compute_driver_statistics(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run Chi-square tests & Cramér's V on mature customers (Stayed vs Churned)."""
    mature = df[df["Customer_Status"].isin(["Stayed", "Churned"])].copy()
    categorical_drivers = [
        "Contract",
        "Internet_Type",
        "Online_Security",
        "Premium_Support",
        "Value_Deal",
        "Payment_Method",
        "Paperless_Billing",
        "Online_Backup",
        "Device_Protection_Plan",
        "Age_Group",
        "State",
        "Tenure_Group",
        "Gender",
    ]
    results = []
    for col in categorical_drivers:
        ct = pd.crosstab(mature[col], mature["Customer_Status"])
        chi2, p_val, dof, _ = chi2_contingency(ct)
        v = cramers_v(ct)
        results.append(
            {
                "feature": col,
                "chi2_statistic": round(float(chi2), 2),
                "p_value": float(p_val),
                "dof": int(dof),
                "cramers_v": round(v, 4),
                "statistically_significant_0_01": bool(p_val < 0.01),
            }
        )
    results.sort(key=lambda x: x["cramers_v"], reverse=True)
    return results


def _build_segment_table(
    df: pd.DataFrame, col: str, total_churned: int
) -> list[dict[str, Any]]:
    """Aggregate customer volume, churn rate, churn share, and lost MRR per segment."""
    ct = pd.crosstab(df[col], df["Customer_Status"])
    ct["Total"] = ct.sum(axis=1)
    ct["Churn_Rate_Pct"] = (ct.get("Churned", 0) / ct["Total"] * 100).round(2)
    ct["Share_of_Churn_Pct"] = (ct.get("Churned", 0) / total_churned * 100).round(2)
    mrr_lost = df[df["Customer_Status"] == "Churned"].groupby(col)["Monthly_Charge_Clean"].sum()
    rows = []
    for idx, row in ct.sort_values("Churn_Rate_Pct", ascending=False).iterrows():
        rows.append(
            {
                "segment": str(idx),
                "total_customers": int(row["Total"]),
                "churned_customers": int(row.get("Churned", 0)),
                "churn_rate_pct": float(row["Churn_Rate_Pct"]),
                "share_of_churn_pct": float(row["Share_of_Churn_Pct"]),
                "churned_mrr": round(float(mrr_lost.get(idx, 0.0)), 2),
            }
        )
    return rows


def compute_kpi_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core BA KPIs, segment churn rates, and revenue-at-risk metrics."""
    total_customers = int(len(df))
    status_counts = df["Customer_Status"].value_counts().to_dict()
    total_churned = int(status_counts.get("Churned", 0))
    total_stayed = int(status_counts.get("Stayed", 0))
    new_joiners = int(status_counts.get("Joined", 0))

    overall_churn_rate = round(total_churned / total_customers * 100, 2)
    mature_churn_rate = round(total_churned / (total_churned + total_stayed) * 100, 2)

    churned_df = df[df["Customer_Status"] == "Churned"]
    stayed_df = df[df["Customer_Status"] == "Stayed"]
    joined_df = df[df["Customer_Status"] == "Joined"]

    churned_mrr = float(churned_df["Monthly_Charge_Clean"].fillna(0).sum())
    active_mrr = float(
        df[df["Customer_Status"].isin(["Stayed", "Joined"])]["Monthly_Charge_Clean"]
        .fillna(0)
        .sum()
    )
    churned_total_rev = float(churned_df["Total_Revenue"].sum())
    total_portfolio_rev = float(df["Total_Revenue"].sum())

    # Active high-risk cohort: Month-to-Month + Fiber Optic + No Online_Security + No Premium_Support
    high_risk_active = df[
        df["Customer_Status"].isin(["Stayed", "Joined"])
        & (df["Contract"] == "Month-to-Month")
        & (df["Internet_Type"] == "Fiber Optic")
        & (df["Online_Security"] == "No")
        & (df["Premium_Support"] == "No")
    ]
    high_risk_mrr = float(high_risk_active["Monthly_Charge_Clean"].fillna(0).sum())

    summary = {
        "executive_kpis": {
            "total_customers": total_customers,
            "new_joiners": new_joiners,
            "total_stayed": total_stayed,
            "total_churned": total_churned,
            "overall_churn_rate_pct": overall_churn_rate,
            "mature_base_churn_rate_pct": mature_churn_rate,
            "churned_mrr_usd": round(churned_mrr, 2),
            "churned_arr_usd": round(churned_mrr * 12, 2),
            "active_mrr_usd": round(active_mrr, 2),
            "churned_historical_revenue_usd": round(churned_total_rev, 2),
            "total_portfolio_revenue_usd": round(total_portfolio_rev, 2),
            "avg_monthly_charge_churned": round(float(churned_df["Monthly_Charge_Clean"].mean()), 2),
            "avg_monthly_charge_stayed": round(float(stayed_df["Monthly_Charge_Clean"].mean()), 2),
            "avg_monthly_charge_joined": round(float(joined_df["Monthly_Charge_Clean"].mean()), 2),
        },
        "active_high_risk_cohort": {
            "definition": "Active (Stayed/Joined) & Month-to-Month & Fiber Optic & No Online Security & No Premium Support",
            "customer_count": int(len(high_risk_active)),
            "monthly_revenue_at_risk_usd": round(high_risk_mrr, 2),
            "annualized_revenue_at_risk_usd": round(high_risk_mrr * 12, 2),
        },
        "implied_billing_months_by_status": {
            status: {
                "mean": round(float(grp["Implied_Billing_Months"].mean()), 2),
                "median": round(float(grp["Implied_Billing_Months"].median()), 2),
            }
            for status, grp in df.groupby("Customer_Status")
        },
        "driver_significance_cramers_v": compute_driver_statistics(df),
        "segments": {
            "contract": _build_segment_table(df, "Contract", total_churned),
            "internet_type": _build_segment_table(df, "Internet_Type", total_churned),
            "online_security": _build_segment_table(df, "Online_Security", total_churned),
            "premium_support": _build_segment_table(df, "Premium_Support", total_churned),
            "payment_method": _build_segment_table(df, "Payment_Method", total_churned),
            "value_deal": _build_segment_table(df, "Value_Deal", total_churned),
            "age_group": _build_segment_table(df, "Age_Group", total_churned),
            "tenure_group": _build_segment_table(df, "Tenure_Group", total_churned),
            "gender": _build_segment_table(df, "Gender", total_churned),
            "top_10_states": [
                r for r in _build_segment_table(df, "State", total_churned) if r["total_customers"] >= 30
            ][:10],
        },
        "top_churn_categories": {
            k: int(v)
            for k, v in churned_df["Churn_Category"].value_counts().to_dict().items()
        },
        "top_10_churn_reasons": {
            k: int(v)
            for k, v in churned_df["Churn_Reason"].value_counts().head(10).to_dict().items()
        },
    }
    return summary


def generate_eda_figures(df: pd.DataFrame, summary: dict[str, Any], out_dir: Path = FIGURES_DIR) -> None:
    """Generate clean, recruiter-ready executive visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Top Structural Churn Drivers (Cramer's V Effect Size)
    drivers_df = pd.DataFrame(summary["driver_significance_cramers_v"]).head(10)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#1E3A8A" if v >= 0.2 else "#3B82F6" if v >= 0.1 else "#94A3B8" for v in drivers_df["cramers_v"]]
    bars = ax.barh(drivers_df["feature"][::-1], drivers_df["cramers_v"][::-1], color=colors[::-1])
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontweight="bold", fontsize=9)
    ax.set_xlim(0, max(drivers_df["cramers_v"]) * 1.18)
    ax.set_xlabel("Bias-Corrected Cramér's V (Effect Size vs. Churn)")
    ax.set_title("Top Statistical Drivers of Customer Churn (Stayed vs. Churned, n=6,007)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "01_churn_driver_effect_sizes.png", dpi=200)
    plt.close(fig)

    # 2. Contract & Protection Add-on Churn Rates
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    contract_df = pd.DataFrame(summary["segments"]["contract"])
    b1 = axes[0].bar(contract_df["segment"], contract_df["churn_rate_pct"], color=["#DC2626", "#F59E0B", "#16A34A"])
    for bar, row in zip(b1, contract_df.itertuples()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{row.churn_rate_pct:.1f}%\n(n={row.churned_customers})",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    axes[0].set_ylim(0, 58)
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_title("Churn Rate by Contract Type", fontweight="bold")

    sec_df = pd.DataFrame(summary["segments"]["online_security"])
    b2 = axes[1].bar(sec_df["segment"], sec_df["churn_rate_pct"], color=["#DC2626", "#2563EB", "#16A34A"])
    for bar, row in zip(b2, sec_df.itertuples()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{row.churn_rate_pct:.1f}%\n(n={row.churned_customers})",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
    axes[1].set_ylim(0, 58)
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_title("Churn Rate by Online Security Adoption", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "02_contract_and_security_churn.png", dpi=200)
    plt.close(fig)

    # 3. Tenure Group Churn Rate (Zero-based y-axis to avoid visual distortion)
    tenure_order = ["< 6 Months", "6-12 Months", "12-18 Months", "18-24 Months", ">= 24 Months"]
    t_df = pd.DataFrame(summary["segments"]["tenure_group"]).set_index("segment").loc[tenure_order].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(t_df["segment"], t_df["churn_rate_pct"], color="#2563EB", width=0.55)
    ax.axhline(summary["executive_kpis"]["overall_churn_rate_pct"], color="#DC2626", linestyle="--", linewidth=1.4, label="Portfolio Avg (27.0%)")
    for bar, val in zip(bars, t_df["churn_rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylim(0, 40)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Tenure Group (Flat ~26–28% Across Cohorts)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "03_tenure_cohort_churn_rate.png", dpi=200)
    plt.close(fig)

    # 4. Top Churn Reasons & Categories
    reasons = pd.Series(summary["top_10_churn_reasons"]).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.barh(reasons.index, reasons.values, color="#4F46E5")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 4, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontweight="bold", fontsize=9)
    ax.set_xlim(0, reasons.max() * 1.15)
    ax.set_xlabel("Churned Customers")
    ax.set_title("Top 10 Reported Churn Reasons (n=1,732 Churned Customers)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "04_top_churn_reasons.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Compute KPI summary, save JSON report, and generate EDA figures."""
    df, _ = load_and_clean(save_outputs=True)
    summary = compute_kpi_summary(df)
    KPI_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    KPI_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generate_eda_figures(df, summary)
    print("Executive KPI Summary:")
    print(json.dumps(summary["executive_kpis"], indent=2))
    print("\nActive High-Risk Cohort:")
    print(json.dumps(summary["active_high_risk_cohort"], indent=2))
    print(f"\nSaved KPI summary to: {display_path(KPI_SUMMARY_PATH)}")
    print(f"Saved EDA figures to: {display_path(FIGURES_DIR)}")


if __name__ == "__main__":
    main()
