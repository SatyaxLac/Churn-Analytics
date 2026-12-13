"""Execute SQL audit and KPI segmentation scripts against SQLite analytics DB."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import SQL_DIR, SQLITE_DB_PATH
from src.data_cleaning import load_and_clean


def split_sql_statements(sql_text: str) -> list[str]:
    """Split a SQL script into individual non-empty statements."""
    lines = [
        line for line in sql_text.splitlines()
        if not line.strip().startswith("--")
    ]
    cleaned_sql = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned_sql.split(";") if stmt.strip()]


def run_sql_script(script_path: Path, db_path: Path = SQLITE_DB_PATH) -> list[pd.DataFrame]:
    """Execute all SELECT statements in a SQL file and return DataFrames."""
    if not db_path.exists():
        load_and_clean(save_outputs=True)

    sql_text = script_path.read_text(encoding="utf-8")
    statements = split_sql_statements(sql_text)
    results: list[pd.DataFrame] = []

    with sqlite3.connect(db_path) as conn:
        for stmt in statements:
            df = pd.read_sql_query(stmt, conn)
            results.append(df)
    return results


def main() -> None:
    """Run both SQL audit and KPI segmentation scripts and print summaries."""
    load_and_clean(save_outputs=True)

    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        print(f"\n{'=' * 70}")
        print(f"EXECUTING: {sql_file.name}")
        print("=" * 70)
        tables = run_sql_script(sql_file)
        for idx, df in enumerate(tables, start=1):
            print(f"\n--- Query {idx} ---")
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
