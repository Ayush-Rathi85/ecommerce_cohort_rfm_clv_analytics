-- SKU Revenue Concentration (Pareto 80/20 Audit) Across Active Catalog
WITH sku_rev AS (
    SELECT t.StockCode,
           MAX(p.description) AS description,
           COUNT(DISTINCT t.InvoiceNo) AS order_appearances,
           SUM(t.Quantity) AS total_units,
           ROUND(SUM(t.LineRevenue), 2) AS sku_gmv
    FROM fact_transactions t
    JOIN dim_products p ON t.StockCode = p.StockCode
    GROUP BY t.StockCode
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (ORDER BY sku_gmv DESC) AS sku_rank,
           COUNT(*) OVER () AS total_skus,
           ROUND(100.0 * SUM(sku_gmv) OVER (ORDER BY sku_gmv DESC) / SUM(sku_gmv) OVER (), 2) AS cum_gmv_pct
    FROM sku_rev
)
SELECT sku_rank, StockCode, description, order_appearances, total_units, sku_gmv, cum_gmv_pct,
       ROUND(100.0 * sku_rank / total_skus, 2) AS cum_sku_pct
FROM ranked
WHERE sku_rank <= 20
ORDER BY sku_rank;
