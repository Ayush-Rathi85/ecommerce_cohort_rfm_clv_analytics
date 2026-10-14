-- Acquisition Cohort Retention by Month Index (M0 through M12)
WITH cust_activity AS (
    SELECT DISTINCT t.CustomerID, c.cohort_month, t.YearMonth,
           ((CAST(SUBSTR(t.YearMonth, 1, 4) AS INT) - CAST(SUBSTR(c.cohort_month, 1, 4) AS INT)) * 12
            + (CAST(SUBSTR(t.YearMonth, 6, 2) AS INT) - CAST(SUBSTR(c.cohort_month, 6, 2) AS INT))) AS month_index
    FROM fact_transactions t
    JOIN dim_customers c ON t.CustomerID = c.CustomerID
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(DISTINCT CustomerID) AS cohort_size
    FROM dim_customers
    GROUP BY cohort_month
)
SELECT a.cohort_month, cs.cohort_size, a.month_index,
       COUNT(DISTINCT a.CustomerID) AS retained_customers,
       ROUND(100.0 * COUNT(DISTINCT a.CustomerID) / cs.cohort_size, 2) AS retention_pct
FROM cust_activity a
JOIN cohort_sizes cs ON a.cohort_month = cs.cohort_month
WHERE a.month_index >= 0
GROUP BY a.cohort_month, cs.cohort_size, a.month_index
ORDER BY a.cohort_month, a.month_index;
