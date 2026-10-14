-- RFM Quintile Scoring (NTILE Window Functions) & Segment Revenue Concentration
WITH snapshot AS (
    SELECT MAX(InvoiceDate) AS max_date FROM fact_transactions
),
rfm_base AS (
    SELECT t.CustomerID,
           CAST(JULIANDAY((SELECT max_date FROM snapshot)) - JULIANDAY(MAX(t.InvoiceDate)) AS INT) AS recency_days,
           COUNT(DISTINCT t.InvoiceNo) AS frequency,
           ROUND(SUM(t.LineRevenue), 2) AS monetary
    FROM fact_transactions t
    GROUP BY t.CustomerID
),
rfm_scores AS (
    SELECT *,
           NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
           NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
           NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
    FROM rfm_base
),
segmented AS (
    SELECT *,
           CASE
               WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
               WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal Customers'
               WHEN r_score >= 4 AND f_score <= 2 THEN 'Recent / Promising'
               WHEN r_score <= 2 AND f_score >= 3 THEN 'At-Risk High Value'
               WHEN r_score <= 2 AND f_score <= 2 THEN 'Hibernating / Lost'
               ELSE 'Potential Loyalists'
           END AS rfm_segment
    FROM rfm_scores
)
SELECT rfm_segment,
       COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS customer_share_pct,
       ROUND(AVG(recency_days), 1) AS avg_recency_days,
       ROUND(AVG(frequency), 2) AS avg_frequency,
       ROUND(AVG(monetary), 2) AS avg_monetary,
       ROUND(SUM(monetary), 2) AS segment_gmv,
       ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 2) AS gmv_share_pct
FROM segmented
GROUP BY rfm_segment
ORDER BY segment_gmv DESC;
