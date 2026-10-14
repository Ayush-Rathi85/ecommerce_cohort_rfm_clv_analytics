"""End-to-end ETL, SQL Star Schema, RFM Segmentation, and Temporal CLV Pipeline."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SQL_DIR = PROJECT_ROOT / "sql"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SQL_RESULTS_DIR = OUTPUTS_DIR / "sql_results"

DEFAULT_PARQUET_PATH = DATA_DIR / "uci_online_retail_clean.parquet"
DEFAULT_DB_PATH = DATA_DIR / "ecommerce_retail_analytics.db"
DEFAULT_MANIFEST_PATH = OUTPUTS_DIR / "metrics_manifest.json"

TEMPORAL_CUTOFF = "2011-09-09"

CLV_FEATURE_COLS = [
    "recency_days",
    "tenure_days",
    "frequency",
    "total_spend",
    "total_units",
    "unique_skus",
    "aov",
    "mean_line_rev",
    "active_months",
    "interpurchase_days",
    "units_per_order",
    "hist_returns_cnt",
    "hist_return_val",
    "is_uk",
]


def split_sales_and_returns(raw_df: pd.DataFrame):
    """Split raw UCI Online Retail transactions into valid identified sales and returns."""
    df = raw_df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["LineRevenue"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df["IsCancelled"] = df["InvoiceNo"].str.startswith("C").astype(int)
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    returns = df[(df["IsCancelled"] == 1) | (df["Quantity"] < 0)].copy()
    sales = df[
        (df["IsCancelled"] == 0)
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & df["CustomerID"].notna()
    ].copy()
    sales["CustomerID"] = sales["CustomerID"].astype(int)
    return sales, returns


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars into strict RFC-8259 JSON types."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def _load_rfm_cte_query(sql_dir: Path = SQL_DIR) -> str:
    """Extract the CTE definitions from sql/03_rfm_segmentation_and_pareto.sql."""
    sql_text = (sql_dir / "03_rfm_segmentation_and_pareto.sql").read_text(encoding="utf-8")
    marker = "SELECT rfm_segment,"
    idx = sql_text.find(marker)
    if idx == -1:
        raise ValueError("Could not locate final SELECT in 03_rfm_segmentation_and_pareto.sql")
    cte_prefix = sql_text[:idx].strip()
    return f"{cte_prefix}\nSELECT CustomerID, rfm_segment FROM segmented;"


def compute_rfm_segments(conn: sqlite3.Connection, sql_dir: Path = SQL_DIR) -> pd.DataFrame:
    """Compute per-customer RFM segments using the exact SQLite NTILE(5) CTE query."""
    query = _load_rfm_cte_query(sql_dir=sql_dir)
    return pd.read_sql_query(query, conn)


def build_temporal_clv_dataset(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame | None = None,
    cutoff: str = TEMPORAL_CUTOFF,
) -> pd.DataFrame:
    """Build leakage-free pre-cutoff customer features and post-cutoff 90-day targets."""
    cutoff_ts = pd.Timestamp(cutoff)
    sales = sales_df.copy()
    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])
    if "YearMonth" not in sales.columns:
        sales["YearMonth"] = sales["InvoiceDate"].dt.to_period("M").astype(str)
    if "LineRevenue" not in sales.columns:
        sales["LineRevenue"] = (sales["Quantity"] * sales["UnitPrice"]).round(2)

    pre_sales = sales[sales["InvoiceDate"] <= cutoff_ts].copy()
    post_sales = sales[sales["InvoiceDate"] > cutoff_ts].copy()

    cust = (
        pre_sales.groupby("CustomerID")
        .agg(
            recency_days=("InvoiceDate", lambda s: int((cutoff_ts - s.max()).days)),
            tenure_days=("InvoiceDate", lambda s: int((cutoff_ts - s.min()).days)),
            span_days=("InvoiceDate", lambda s: int((s.max() - s.min()).days)),
            frequency=("InvoiceNo", "nunique"),
            total_spend=("LineRevenue", "sum"),
            total_units=("Quantity", "sum"),
            unique_skus=("StockCode", "nunique"),
            mean_line_rev=("LineRevenue", "mean"),
            active_months=("YearMonth", "nunique"),
            country=("Country", "first"),
        )
        .reset_index()
    )

    cust["total_spend"] = cust["total_spend"].round(2)
    cust["aov"] = (cust["total_spend"] / cust["frequency"]).round(4)
    cust["units_per_order"] = (cust["total_units"] / cust["frequency"]).round(4)
    cust["interpurchase_days"] = np.where(
        cust["frequency"] > 1,
        cust["span_days"] / (cust["frequency"] - 1),
        cust["tenure_days"].astype(float),
    ).round(4)
    cust["is_uk"] = (cust["country"] == "United Kingdom").astype(int)

    if returns_df is not None and len(returns_df) > 0:
        ret = returns_df.copy()
        ret["InvoiceDate"] = pd.to_datetime(ret["InvoiceDate"])
        pre_ret = ret[(ret["InvoiceDate"] <= cutoff_ts) & ret["CustomerID"].notna()].copy()
        if len(pre_ret) > 0:
            pre_ret["CustomerID"] = pre_ret["CustomerID"].astype(int)
            ret_agg = (
                pre_ret.groupby("CustomerID")
                .agg(
                    hist_returns_cnt=("InvoiceNo", "count"),
                    hist_return_val=("LineRevenue", lambda s: float(np.abs(s).sum())),
                )
                .reset_index()
            )
            cust = cust.merge(ret_agg, on="CustomerID", how="left")
        else:
            cust["hist_returns_cnt"] = 0
            cust["hist_return_val"] = 0.0
    else:
        cust["hist_returns_cnt"] = 0
        cust["hist_return_val"] = 0.0

    cust["hist_returns_cnt"] = cust["hist_returns_cnt"].fillna(0).astype(int)
    cust["hist_return_val"] = cust["hist_return_val"].fillna(0.0).round(2)

    post_agg = (
        post_sales.groupby("CustomerID")
        .agg(future_90d_spend=("LineRevenue", "sum"))
        .reset_index()
    )
    cust = cust.merge(post_agg, on="CustomerID", how="left")
    cust["future_90d_spend"] = cust["future_90d_spend"].fillna(0.0).round(2)
    cust["target_repeat_90d"] = (cust["future_90d_spend"] > 0).astype(int)

    return cust.drop(columns=["span_days", "country"])


def train_repeat_and_clv_models(clv_df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Train 4 repeat-purchase classifiers, 90-day log-CLV regressor, SHAP & deciles."""
    X = clv_df[CLV_FEATURE_COLS].copy()
    y = clv_df["target_repeat_90d"].astype(int)
    y_spend = clv_df["future_90d_spend"].astype(float)

    idx = np.arange(len(clv_df))
    tr_idx, te_idx = train_test_split(
        idx, test_size=0.25, stratify=y, random_state=random_state
    )

    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
    ys_tr, ys_te = y_spend.iloc[tr_idx], y_spend.iloc[te_idx]

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradBoost": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=20,
            random_state=random_state,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            num_leaves=23,
            learning_rate=0.05,
            min_child_samples=20,
            random_state=random_state,
            verbose=-1,
        ),
    }

    benchmarks = []
    fitted = {}
    test_probs = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_sec = round(time.perf_counter() - t0, 2)
        prob_te = model.predict_proba(X_te)[:, 1]
        pred_te = (prob_te >= 0.5).astype(int)
        benchmarks.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_te, prob_te)), 4),
                "avg_prec": round(float(average_precision_score(y_te, prob_te)), 4),
                "precision": round(float(precision_score(y_te, pred_te, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, pred_te, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, pred_te, zero_division=0)), 4),
                "train_sec": train_sec,
            }
        )
        fitted[name] = model
        test_probs[name] = prob_te

    benchmarks.sort(key=lambda r: r["roc_auc"], reverse=True)
    best_row = benchmarks[0]
    best_name = best_row["model"]
    best_model = fitted[best_name]

    # Companion 90-day log-spend regressor
    reg = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        random_state=random_state,
    )
    reg.fit(X_tr, np.log1p(ys_tr))
    log_pred_te = np.clip(reg.predict(X_te), 0.0, None)
    spend_pred_te = np.expm1(log_pred_te)
    clv_log_r2 = round(float(r2_score(np.log1p(ys_te), log_pred_te)), 4)
    clv_mae_gbp = round(float(mean_absolute_error(ys_te, spend_pred_te)), 2)

    # LightGBM TreeSHAP (pred_contrib=True)
    lgb_model = fitted["LightGBM"]
    contribs = lgb_model.predict(X_te, pred_contrib=True)[:, :-1]
    mean_abs_shap = np.abs(contribs).mean(axis=0)
    shap_top = [
        {"feature": feat, "mean_abs_shap": round(float(val), 4)}
        for feat, val in sorted(
            zip(CLV_FEATURE_COLS, mean_abs_shap), key=lambda kv: kv[1], reverse=True
        )[:10]
    ]

    # Decile targeting curve on held-out test set
    test_eval = pd.DataFrame(
        {
            "prob": test_probs[best_name],
            "target": y_te.to_numpy(),
            "future_spend": ys_te.to_numpy(),
        }
    ).sort_values("prob", ascending=False).reset_index(drop=True)

    base_repeat_rate = float(test_eval["target"].mean())
    total_test_future_spend = float(test_eval["future_spend"].sum())
    chunks = np.array_split(test_eval, 10)
    deciles = []
    cum_spend = 0.0
    for i, chunk in enumerate(chunks, 1):
        rr = float(chunk["target"].mean())
        tot_sp = float(chunk["future_spend"].sum())
        avg_sp = float(chunk["future_spend"].mean())
        cum_spend += tot_sp
        deciles.append(
            {
                "decile": f"D{i}",
                "customers": int(len(chunk)),
                "repeat_rate": rr,
                "avg_future_spend": round(avg_sp, 2),
                "total_future_spend": round(tot_sp, 2),
                "lift": round(rr / base_repeat_rate, 2) if base_repeat_rate > 0 else 0.0,
                "repeat_rate_pct": round(rr * 100.0, 2),
                "cum_spend_capture_pct": round(
                    100.0 * cum_spend / total_test_future_spend, 1
                )
                if total_test_future_spend > 0
                else 0.0,
            }
        )

    # Score full pre-cutoff cohort for fact_clv_predictions
    split_labels = np.array(["train"] * len(clv_df), dtype=object)
    split_labels[te_idx] = "test"
    full_probs = best_model.predict_proba(X)[:, 1]
    full_log_spend = np.clip(reg.predict(X), 0.0, None)
    full_pred_spend = np.expm1(full_log_spend)

    preds_df = clv_df[
        [
            "CustomerID",
            "recency_days",
            "frequency",
            "total_spend",
            "target_repeat_90d",
            "future_90d_spend",
        ]
    ].copy()
    preds_df["pred_repeat_prob"] = np.round(full_probs, 4)
    preds_df["pred_90d_clv"] = np.round(full_pred_spend, 2)
    preds_df["split"] = split_labels

    return {
        "ml_n_customers": int(len(clv_df)),
        "ml_train": int(len(tr_idx)),
        "ml_test": int(len(te_idx)),
        "ml_base_repeat_pct": round(base_repeat_rate * 100.0, 2),
        "best_model": best_name,
        "best_auc": best_row["roc_auc"],
        "clv_log_r2": clv_log_r2,
        "clv_mae_gbp": clv_mae_gbp,
        "top3_decile_spend_capture_pct": deciles[2]["cum_spend_capture_pct"],
        "d1_lift": deciles[0]["lift"],
        "benchmarks": benchmarks,
        "shap_top": shap_top,
        "deciles": deciles,
        "predictions_df": preds_df,
        "benchmarks_df": pd.DataFrame(benchmarks),
        "fitted_models": fitted,
        "regressor": reg,
        "split_indices": (tr_idx, te_idx),
    }


def _build_dim_customers(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    dim = (
        df.groupby("CustomerID")
        .agg(
            first_order_date=("InvoiceDate", lambda s: s.min().strftime("%Y-%m-%d")),
            last_order_date=("InvoiceDate", lambda s: s.max().strftime("%Y-%m-%d")),
            country=("Country", "first"),
            total_orders=("InvoiceNo", "nunique"),
            total_units=("Quantity", "sum"),
            total_spend=("LineRevenue", "sum"),
            cohort_month=("YearMonth", "min"),
        )
        .reset_index()
    )
    dim["total_spend"] = dim["total_spend"].round(2)
    return dim


def _build_dim_products(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.copy()
    df["StockCode"] = df["StockCode"].astype(str)
    dim = (
        df.groupby("StockCode")
        .agg(
            description=("Description", lambda s: s.dropna().astype(str).iloc[0] if len(s.dropna()) else ""),
            avg_unit_price=("UnitPrice", "mean"),
            total_units_sold=("Quantity", "sum"),
            total_revenue=("LineRevenue", "sum"),
        )
        .reset_index()
    )
    dim["avg_unit_price"] = dim["avg_unit_price"].round(2)
    dim["total_revenue"] = dim["total_revenue"].round(2)
    return dim


def update_sqlite_database(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
    sql_dir: Path = SQL_DIR,
) -> None:
    """Rebuild the 6-table SQLite star schema with rfm_segment in dim_customers."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    sales = sales_df.copy()
    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])
    if "YearMonth" not in sales.columns:
        sales["YearMonth"] = sales["InvoiceDate"].dt.to_period("M").astype(str)
    if "LineRevenue" not in sales.columns:
        sales["LineRevenue"] = (sales["Quantity"] * sales["UnitPrice"]).round(2)

    fact_tx = sales[
        [
            "InvoiceNo",
            "StockCode",
            "CustomerID",
            "InvoiceDate",
            "YearMonth",
            "Quantity",
            "UnitPrice",
            "LineRevenue",
            "Country",
        ]
    ].copy()
    fact_tx["StockCode"] = fact_tx["StockCode"].astype(str)
    fact_tx["InvoiceDate"] = fact_tx["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")

    ret = returns_df.copy()
    ret["InvoiceDate"] = pd.to_datetime(ret["InvoiceDate"])
    if "YearMonth" not in ret.columns:
        ret["YearMonth"] = ret["InvoiceDate"].dt.to_period("M").astype(str)
    if "LineRevenue" not in ret.columns:
        ret["LineRevenue"] = (ret["Quantity"] * ret["UnitPrice"]).round(2)
    fact_ret = ret[
        [
            "InvoiceNo",
            "StockCode",
            "CustomerID",
            "InvoiceDate",
            "YearMonth",
            "Quantity",
            "UnitPrice",
            "LineRevenue",
            "Country",
        ]
    ].copy()
    fact_ret["StockCode"] = fact_ret["StockCode"].astype(str)
    fact_ret["InvoiceDate"] = fact_ret["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")

    dim_customers = _build_dim_customers(sales)
    dim_products = _build_dim_products(sales)

    conn = sqlite3.connect(db_path)
    try:
        fact_tx.to_sql("fact_transactions", conn, if_exists="replace", index=False)
        fact_ret.to_sql("fact_returns", conn, if_exists="replace", index=False)
        dim_products.to_sql("dim_products", conn, if_exists="replace", index=False)
        predictions_df.to_sql("fact_clv_predictions", conn, if_exists="replace", index=False)
        benchmarks_df.to_sql("ref_model_benchmarks", conn, if_exists="replace", index=False)

        # Compute exact SQLite NTILE(5) RFM segments from fact_transactions
        rfm_map = compute_rfm_segments(conn, sql_dir=sql_dir)
        dim_customers = dim_customers.merge(rfm_map, on="CustomerID", how="left")
        dim_customers.to_sql("dim_customers", conn, if_exists="replace", index=False)

        # Create analytical indexes
        index_ddls = [
            "CREATE INDEX IF NOT EXISTS idx_tx_cust ON fact_transactions(CustomerID);",
            "CREATE INDEX IF NOT EXISTS idx_tx_ym ON fact_transactions(YearMonth);",
            "CREATE INDEX IF NOT EXISTS idx_tx_inv ON fact_transactions(InvoiceNo);",
            "CREATE INDEX IF NOT EXISTS idx_tx_prod ON fact_transactions(StockCode);",
            "CREATE INDEX IF NOT EXISTS idx_cust_cohort ON dim_customers(cohort_month);",
            "CREATE INDEX IF NOT EXISTS idx_cust_rfm ON dim_customers(rfm_segment);",
            "CREATE INDEX IF NOT EXISTS idx_ret_ym ON fact_returns(YearMonth);",
        ]
        for ddl in index_ddls:
            conn.execute(ddl)
        conn.commit()
    finally:
        conn.close()


def export_sql_queries(
    db_path: Path = DEFAULT_DB_PATH,
    sql_dir: Path = SQL_DIR,
    out_dir: Path = SQL_RESULTS_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute sql/01..05*.sql against SQLite and export CSVs to outputs/sql_results/."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    conn = sqlite3.connect(db_path)
    try:
        for sql_file in sorted(Path(sql_dir).glob("0[1-5]*.sql")):
            query = sql_file.read_text(encoding="utf-8")
            df = pd.read_sql_query(query, conn)
            csv_path = out_dir / f"{sql_file.stem}.csv"
            df.to_csv(csv_path, index=False)
            results[sql_file.stem] = df
    finally:
        conn.close()
    return results


def run_pipeline(
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    sql_dir: Path = SQL_DIR,
    sql_results_dir: Path = SQL_RESULTS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_xlsx_path: Path | None = None,
) -> dict[str, Any]:
    """Run the complete pipeline: load data, model CLV/repeat, update DB, run SQL & write strict manifest."""
    if raw_xlsx_path is not None and Path(raw_xlsx_path).exists():
        raw_df = pd.read_excel(raw_xlsx_path)
        n_raw = int(len(raw_df))
        n_missing_cid = int(raw_df["CustomerID"].isna().sum())
        sales_df, returns_df = split_sales_and_returns(raw_df)
    else:
        sales_df = pd.read_parquet(parquet_path)
        sales_df["InvoiceDate"] = pd.to_datetime(sales_df["InvoiceDate"])
        sales_df["CustomerID"] = sales_df["CustomerID"].astype(int)
        # Read fact_returns BEFORE update_sqlite_database replaces DB tables
        conn_read = sqlite3.connect(db_path)
        try:
            returns_df = pd.read_sql_query("SELECT * FROM fact_returns", conn_read)
        finally:
            conn_read.close()
        returns_df["InvoiceDate"] = pd.to_datetime(returns_df["InvoiceDate"])
        n_raw = 541909
        n_missing_cid = 132220

    clv_df = build_temporal_clv_dataset(sales_df, returns_df, cutoff=TEMPORAL_CUTOFF)
    ml_out = train_repeat_and_clv_models(clv_df, random_state=42)

    update_sqlite_database(
        sales_df=sales_df,
        returns_df=returns_df,
        predictions_df=ml_out["predictions_df"],
        benchmarks_df=ml_out["benchmarks_df"],
        db_path=db_path,
        sql_dir=sql_dir,
    )

    sql_tables = export_sql_queries(
        db_path=db_path, sql_dir=sql_dir, out_dir=sql_results_dir
    )

    # Compute executive KPIs from clean sales & returns + SQL outputs
    n_valid_sales = int(len(sales_df))
    n_returns = int(len(returns_df))
    n_customers = int(sales_df["CustomerID"].nunique())
    n_orders = int(sales_df["InvoiceNo"].nunique())
    n_products = int(sales_df["StockCode"].astype(str).nunique())
    n_countries = int(sales_df["Country"].nunique())

    gross_gmv = round(float(sales_df["LineRevenue"].sum()), 2)
    returns_val = round(
        float(returns_df.loc[returns_df["CustomerID"].notna(), "LineRevenue"].abs().sum()),
        2,
    )
    net_gmv = round(gross_gmv - returns_val, 2)
    aov = round(gross_gmv / n_orders, 2)

    n_return_invoices = int(returns_df["InvoiceNo"].nunique())
    cancel_rate_orders_pct = round(
        100.0 * n_return_invoices / (n_orders + n_return_invoices), 2
    )

    cust_spend = sales_df.groupby("CustomerID")["LineRevenue"].sum().sort_values(ascending=False)
    top20_n = int(round(0.20 * len(cust_spend)))
    top20_gmv_share_pct = round(
        100.0 * float(cust_spend.iloc[:top20_n].sum()) / float(cust_spend.sum()), 2
    )
    orders_per_cust = sales_df.groupby("CustomerID")["InvoiceNo"].nunique()
    repeat_cust_rate_pct = round(100.0 * float((orders_per_cust >= 2).mean()), 2)

    cohort_df = sql_tables["02_cohort_retention_matrix"]
    cohort_avg_retention = {
        f"M{m}": round(float(cohort_df.loc[cohort_df["month_index"] == m, "retention_pct"].mean()), 1)
        for m in (1, 3, 6, 11)
    }

    manifest = {
        "dataset": "UCI Online Retail (Official UK E-Commerce, 2010-12 to 2011-12)",
        "url": UCI_URL,
        "n_raw": n_raw,
        "n_valid_sales": n_valid_sales,
        "n_returns": n_returns,
        "n_missing_cid": n_missing_cid,
        "n_customers": n_customers,
        "n_orders": n_orders,
        "n_products": n_products,
        "n_countries": n_countries,
        "gross_gmv": gross_gmv,
        "returns_val": returns_val,
        "net_gmv": net_gmv,
        "aov": aov,
        "cancel_rate_orders_pct": cancel_rate_orders_pct,
        "top20_gmv_share_pct": top20_gmv_share_pct,
        "repeat_cust_rate_pct": repeat_cust_rate_pct,
        "cohort_avg_retention": cohort_avg_retention,
        "ml_n_customers": ml_out["ml_n_customers"],
        "ml_train": ml_out["ml_train"],
        "ml_test": ml_out["ml_test"],
        "ml_base_repeat_pct": ml_out["ml_base_repeat_pct"],
        "best_model": ml_out["best_model"],
        "best_auc": ml_out["best_auc"],
        "clv_log_r2": ml_out["clv_log_r2"],
        "clv_mae_gbp": ml_out["clv_mae_gbp"],
        "top3_decile_spend_capture_pct": ml_out["top3_decile_spend_capture_pct"],
        "d1_lift": ml_out["d1_lift"],
        "benchmarks": ml_out["benchmarks"],
        "shap_top": ml_out["shap_top"],
        "monthly": sql_tables["01_monthly_gmv_mom_and_returns"].to_dict(orient="records"),
        "rfm": sql_tables["03_rfm_segmentation_and_pareto"].to_dict(orient="records"),
        "countries": sql_tables["04_country_market_concentration"].to_dict(orient="records"),
        "deciles": ml_out["deciles"],
    }

    clean_manifest = sanitize_for_json(manifest)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(clean_manifest, indent=2, allow_nan=False)
    manifest_path.write_text(manifest_text + "\n", encoding="utf-8")
    return clean_manifest


if __name__ == "__main__":
    m = run_pipeline()
    print(
        f"Pipeline complete | sales={m['n_valid_sales']:,} | returns={m['n_returns']:,} | "
        f"best={m['best_model']} (AUC={m['best_auc']:.4f}) | "
        f"CLV R2={m['clv_log_r2']:.4f} | Top3={m['top3_decile_spend_capture_pct']:.1f}%"
    )
