"""Acceptance & regression tests for E-Commerce cohort, RFM, and CLV analytics pipeline."""
import json
import sqlite3
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as ecom_pipeline
from pipeline import split_sales_and_returns


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {constant}")


def test_split_sales_and_returns():
    raw = pd.DataFrame(
        [
            {"InvoiceNo": "536365", "StockCode": "85123A", "Quantity": 6, "InvoiceDate": "2010-12-01 08:26:00", "UnitPrice": 2.55, "CustomerID": 17850.0, "Country": "United Kingdom"},
            {"InvoiceNo": "C536379", "StockCode": "D", "Quantity": -1, "InvoiceDate": "2010-12-01 09:41:00", "UnitPrice": 27.50, "CustomerID": 14527.0, "Country": "United Kingdom"},
            {"InvoiceNo": "536366", "StockCode": "22633", "Quantity": -2, "InvoiceDate": "2010-12-01 08:28:00", "UnitPrice": 1.85, "CustomerID": 17850.0, "Country": "United Kingdom"},
            {"InvoiceNo": "536367", "StockCode": "84879", "Quantity": 4, "InvoiceDate": "2010-12-01 08:34:00", "UnitPrice": 1.69, "CustomerID": None, "Country": "United Kingdom"},
        ]
    )
    sales, returns = split_sales_and_returns(raw)
    assert len(sales) == 1
    assert int(sales["CustomerID"].iloc[0]) == 17850
    assert round(float(sales["LineRevenue"].iloc[0]), 2) == 15.30
    assert len(returns) == 2


def test_sqlite_six_tables_returns_preserved_and_rfm_segment_sync():
    db_path = ROOT / "data" / "ecommerce_retail_analytics.db"
    assert db_path.exists(), f"Missing database: {db_path}"

    expected_tables = {
        "fact_transactions",
        "fact_returns",
        "dim_customers",
        "dim_products",
        "fact_clv_predictions",
        "ref_model_benchmarks",
    }
    with sqlite3.connect(db_path) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert tables == expected_tables

        n_returns = con.execute("SELECT COUNT(*) FROM fact_returns").fetchone()[0]
        assert n_returns == 10624

        dim_cols = {r[1] for r in con.execute("PRAGMA table_info(dim_customers)").fetchall()}
        assert "rfm_segment" in dim_cols
        null_segments = con.execute("SELECT COUNT(*) FROM dim_customers WHERE rfm_segment IS NULL").fetchone()[0]
        assert null_segments == 0

        db_seg_counts = dict(
            con.execute("SELECT rfm_segment, COUNT(*) FROM dim_customers GROUP BY rfm_segment").fetchall()
        )

    rfm_csv = pd.read_csv(ROOT / "outputs" / "sql_results" / "03_rfm_segmentation_and_pareto.csv")
    csv_seg_counts = dict(zip(rfm_csv["rfm_segment"], rfm_csv["customers"].astype(int)))
    assert db_seg_counts == csv_seg_counts


def test_sql_scripts_execute_non_empty():
    db_path = ROOT / "data" / "ecommerce_retail_analytics.db"
    sql_files = sorted((ROOT / "sql").glob("*.sql"))
    assert len(sql_files) == 5
    with sqlite3.connect(db_path) as con:
        for sql_file in sql_files:
            df_res = pd.read_sql_query(sql_file.read_text(encoding="utf-8"), con)
            assert len(df_res) > 0, f"SQL query returned 0 rows: {sql_file.name}"


def test_temporal_cutoff_2011_09_09_leakage_safety():
    db_path = ROOT / "data" / "ecommerce_retail_analytics.db"
    with sqlite3.connect(db_path) as con:
        clv = pd.read_sql_query(
            """
            SELECT p.CustomerID, p.pred_repeat_prob, p.pred_90d_clv, c.first_order_date
            FROM fact_clv_predictions p
            JOIN dim_customers c ON p.CustomerID = c.CustomerID
            """,
            con,
        )
    assert len(clv) == 3362
    assert (pd.to_datetime(clv["first_order_date"]) < pd.Timestamp("2011-09-09")).all()
    assert ((clv["pred_repeat_prob"] >= 0.0) & (clv["pred_repeat_prob"] <= 1.0)).all()
    assert (clv["pred_90d_clv"] >= 0.0).all()

    if hasattr(ecom_pipeline, "build_temporal_clv_dataset"):
        synth = pd.DataFrame(
            [
                # Pre-cutoff only customer -> target_repeat_90d = 0, future_90d_spend = 0
                {"InvoiceNo": "1001", "StockCode": "A1", "Description": "Item A", "Quantity": 2, "InvoiceDate": pd.Timestamp("2011-06-01"), "UnitPrice": 10.0, "CustomerID": 1, "Country": "United Kingdom", "LineRevenue": 20.0},
                # Pre-cutoff + post-cutoff repeat customer -> pre-cutoff spend=30, future=50
                {"InvoiceNo": "1002", "StockCode": "A1", "Description": "Item A", "Quantity": 3, "InvoiceDate": pd.Timestamp("2011-07-15"), "UnitPrice": 10.0, "CustomerID": 2, "Country": "United Kingdom", "LineRevenue": 30.0},
                {"InvoiceNo": "1003", "StockCode": "A2", "Description": "Item B", "Quantity": 5, "InvoiceDate": pd.Timestamp("2011-10-10"), "UnitPrice": 10.0, "CustomerID": 2, "Country": "United Kingdom", "LineRevenue": 50.0},
                # Post-cutoff acquired customer -> MUST be excluded from pre-cutoff cohort
                {"InvoiceNo": "1004", "StockCode": "A1", "Description": "Item A", "Quantity": 4, "InvoiceDate": pd.Timestamp("2011-09-20"), "UnitPrice": 10.0, "CustomerID": 3, "Country": "United Kingdom", "LineRevenue": 40.0},
            ]
        )
        feat_df = ecom_pipeline.build_temporal_clv_dataset(synth)
        assert set(feat_df["CustomerID"].astype(int)) == {1, 2}
        row2 = feat_df.loc[feat_df["CustomerID"] == 2].iloc[0]
        assert int(row2["target_repeat_90d"]) == 1
        assert float(row2["future_90d_spend"]) == 50.0
        spend_col = next(c for c in ("total_spend", "monetary", "pre_spend") if c in feat_df.columns)
        assert float(row2[spend_col]) == 30.0


def test_metrics_manifest_strict_json():
    manifest_path = ROOT / "outputs" / "metrics_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    assert manifest["n_countries"] == 37
    assert manifest["ml_n_customers"] == 3362
    assert manifest["ml_train"] == 2521
    assert manifest["ml_test"] == 841
    assert manifest["monthly"][0]["mom_growth_pct"] is None
