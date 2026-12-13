"""QA reconciliation tests ensuring SQL KPIs match Power BI and Python metrics."""

from src.config import SQL_DIR
from src.data_cleaning import load_and_clean
from src.sql_runner import run_sql_script


def test_sql_audit_script_executes_cleanly() -> None:
    load_and_clean(save_outputs=True)
    tables = run_sql_script(SQL_DIR / "01_data_quality_audit.sql")
    assert len(tables) == 6

    # Query 1: uniqueness
    q1 = tables[0].iloc[0]
    assert int(q1["total_rows"]) == 6418
    assert int(q1["duplicate_id_count"]) == 0

    # Query 3: conditional nulls
    q3 = tables[2].iloc[0]
    assert int(q3["phone_no_with_multiline"]) == 0
    assert int(q3["phone_yes_missing_multiline"]) == 0
    assert int(q3["internet_no_with_type"]) == 0
    assert int(q3["internet_yes_missing_type"]) == 0

    # Query 4: negative Monthly_Charge count
    q4 = tables[3].iloc[0]
    assert int(q4["negative_monthly_charge_count"]) == 107

    # Query 5: accounting identity
    q5 = tables[4].iloc[0]
    assert int(q5["revenue_mismatch_count"]) == 0


def test_sql_kpis_reconcile_with_power_bi_dashboard() -> None:
    load_and_clean(save_outputs=True)
    tables = run_sql_script(SQL_DIR / "02_churn_kpi_and_segmentation.sql")
    assert len(tables) == 11

    exec_kpi = tables[0].iloc[0]
    assert int(exec_kpi["total_customers"]) == 6418
    assert int(exec_kpi["new_joiners"]) == 411
    assert int(exec_kpi["total_churned"]) == 1732
    assert int(exec_kpi["total_stayed"]) == 4275
    assert round(float(exec_kpi["overall_churn_rate_pct"]), 1) == 27.0

    # Contract segmentation check: Month-to-Month = 46.53%
    contract_df = tables[1].set_index("Contract")
    assert round(float(contract_df.loc["Month-to-Month", "churn_rate_pct"]), 2) == 46.53
    assert round(float(contract_df.loc["Two Year", "churn_rate_pct"]), 2) == 2.73
