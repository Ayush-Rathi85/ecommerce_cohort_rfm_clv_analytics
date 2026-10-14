-- Geographic Revenue Share, AOV, Orders/Customer & Cumulative Pareto Share
WITH country_agg AS (
    SELECT Country,
           COUNT(DISTINCT CustomerID) AS customers,
           COUNT(DISTINCT InvoiceNo) AS orders,
           ROUND(SUM(LineRevenue), 2) AS gross_gmv,
           ROUND(SUM(LineRevenue) / COUNT(DISTINCT InvoiceNo), 2) AS aov,
           ROUND(1.0 * COUNT(DISTINCT InvoiceNo) / COUNT(DISTINCT CustomerID), 2) AS orders_per_cust
    FROM fact_transactions
    GROUP BY Country
)
SELECT Country, customers, orders, gross_gmv, aov, orders_per_cust,
       ROUND(100.0 * gross_gmv / SUM(gross_gmv) OVER (), 2) AS gmv_share_pct,
       ROUND(100.0 * SUM(gross_gmv) OVER (ORDER BY gross_gmv DESC) / SUM(gross_gmv) OVER (), 2) AS cum_gmv_pct
FROM country_agg
ORDER BY gross_gmv DESC
LIMIT 15;
