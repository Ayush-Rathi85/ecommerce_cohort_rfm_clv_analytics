-- Monthly Gross GMV, MoM Growth (Window LAG), Order Volume, AOV & Cancellation Leakage
WITH monthly_sales AS (
    SELECT YearMonth,
           COUNT(DISTINCT InvoiceNo) AS orders,
           COUNT(DISTINCT CustomerID) AS active_customers,
           ROUND(SUM(LineRevenue), 2) AS gross_gmv,
           ROUND(SUM(LineRevenue) / COUNT(DISTINCT InvoiceNo), 2) AS aov
    FROM fact_transactions
    GROUP BY YearMonth
),
monthly_returns AS (
    SELECT YearMonth,
           COUNT(DISTINCT InvoiceNo) AS cancelled_invoices,
           ROUND(SUM(ABS(LineRevenue)), 2) AS return_value
    FROM fact_returns
    WHERE CustomerID IS NOT NULL
    GROUP BY YearMonth
)
SELECT s.YearMonth, s.orders, s.active_customers, s.gross_gmv, s.aov,
       COALESCE(r.cancelled_invoices, 0) AS cancelled_invoices,
       COALESCE(r.return_value, 0.0) AS return_value,
       ROUND(s.gross_gmv - COALESCE(r.return_value, 0.0), 2) AS net_gmv,
       ROUND(100.0 * (s.gross_gmv - LAG(s.gross_gmv) OVER (ORDER BY s.YearMonth))
             / NULLIF(LAG(s.gross_gmv) OVER (ORDER BY s.YearMonth), 0), 2) AS mom_growth_pct
FROM monthly_sales s
LEFT JOIN monthly_returns r ON s.YearMonth = r.YearMonth
ORDER BY s.YearMonth;
