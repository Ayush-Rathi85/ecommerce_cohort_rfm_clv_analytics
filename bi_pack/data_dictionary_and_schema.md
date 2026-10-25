# Data Dictionary & Star Schema — UCI Online Retail Analytics

## Star Schema (`data/ecommerce_retail_analytics.db`, 6 Tables)
| Table | Rows | Grain | Purpose |
| :--- | ---: | :--- | :--- |
| `fact_transactions` | 397,884 | 1 row / valid line item | Positive completed sales with valid `CustomerID` across `37` active sales countries |
| `fact_returns` | 10,624 | 1 row / return or credit note | Cancelled (`C*`) invoices and negative adjustments separated from Gross GMV (`30` countries; `38` combined countries including return-only Hong Kong) |
| `dim_customers` | 4,338 | 1 row / customer | Acquisition `cohort_month`, first/last order dates, `country`, orders, units, lifetime spend, and SQLite `NTILE(5)` `rfm_segment` |
| `dim_products` | 3,665 | 1 row / SKU (`StockCode`) | Product catalog, description, average unit price, total units sold, and total revenue |
| `fact_clv_predictions` | 3,362 | 1 row / pre-cutoff customer | Temporal-split (`2,521` train / `841` test; `split` column) 90-day repeat probability & predicted 90-day CLV |
| `ref_model_benchmarks` | 4 | 1 row / classifier | Held-out test metrics (`n = 841`) across Logistic Regression, Random Forest, HistGradBoost, and LightGBM |

## Key Columns in `dim_customers` & `fact_clv_predictions`
- `dim_customers.rfm_segment`: Assigned directly from `sql/03_rfm_segmentation_and_pareto.sql` (`Champions`, `Loyal Customers`, `At-Risk High Value`, `Potential Loyalists`, `Recent / Promising`, `Hibernating / Lost`), supporting `Champions GMV Share (%)` in `bi_pack/powerbi_dax_measures.dax`.
- `fact_clv_predictions.pred_repeat_prob` & `pred_90d_clv`: Predicted 90-day repeat purchase probability and predicted 90-day spend (£) alongside `split` (`train` / `test`).

## Accounting & Leakage Guardrails
- Cancelled invoices (`InvoiceNo LIKE 'C%'`) and negative quantities are routed to `fact_returns` rather than silently dropped or mixed into Gross GMV.
- Anonymous transactions lacking `CustomerID` (`132,220` rows) are excluded from customer-level RFM/cohort metrics to prevent distorting per-customer retention.
- ML models use a strict temporal cutoff (`2011-09-09`): all 14 historical behavioral features come strictly from prior history (`InvoiceDate <= 2011-09-09`), predicting purchases in the final 90 days (`2011-09-10` to `2011-12-09`).
