# E-Commerce Revenue, Cohort Retention, RFM & CLV Analytics

**Author:** Ayush Rathi | M.Sc. Data Science, MAHE | [GitHub](https://github.com/Ayush-Rathi85) | [LinkedIn](https://linkedin.com/in/ayush-rathi04)

End-to-end e-commerce revenue accounting, cohort retention, SQLite `NTILE(5)` RFM segmentation, and temporal 90-day repeat-purchase & CLV modeling on the [UCI Online Retail](https://archive.ics.uci.edu/static/public/352/online+retail.zip) dataset (`541,909` raw transactions → `397,884` valid identified sales across `37` active countries, `10,624` return/cancellation lines across `30` countries / `38` combined, `4,338` customers, `3,665` SKUs).

## Key Findings (`outputs/metrics_manifest.json`)
| Metric | Value | Business Context |
| :--- | :---: | :--- |
| **Gross GMV / Net GMV** | **£8,911,407.90** / **£8,300,065.81** | Separates `10,624` cancellation/return lines (£611,342.09 identified return drag) from Gross GMV |
| **Pareto Concentration (Top 20%)** | **74.62% of GMV** | Strong wholesale/repeat concentration (`65.58%` repeat customer rate; AOV £480.87) |
| **Cohort Retention (M1 / M3 / M6 / M11)** | **20.6% / 23.2% / 24.4% / 31.0%** | 13-month acquisition cohort matrix (`sql/02_cohort_retention_matrix.sql`) |
| **90-Day Repeat-Purchase ROC-AUC** | **0.7353** (`Random Forest`) | Stratified temporal holdout (`2011-09-09` cutoff; `2,521` train / `841` test, `57.19%` base repeat rate) |
| **Top-3 Decile Revenue Capture** | **56.2%** (`1.71×` D1 lift) | Concentrates CRM retention budget on the highest-propensity 30% of buyers |
| **90-Day Log-CLV Regressor** | **R² = 0.2126** (MAE £911.31) | `HistGradientBoostingRegressor` trained on `log1p(future_90d_spend)` |

## Repository Structure
- `src/pipeline.py` — Full pipeline (`split_sales_and_returns`, SQLite `NTILE(5)` RFM segment assignment, temporal `2011-09-09` feature engineering, 4 repeat-purchase classifiers + 90-day log-CLV regressor + LightGBM `pred_contrib=True` SHAP, SQLite star-schema builder, SQL exports, strict RFC-8259 JSON manifest)
- `data/ecommerce_retail_analytics.db` — 6-table relational star-schema SQLite database (`fact_transactions`, `fact_returns`, `dim_customers` with `rfm_segment`, `dim_products`, `fact_clv_predictions`, `ref_model_benchmarks`)
- `sql/01..05*.sql` — 5 SQL scripts (MoM GMV via `LAG`, 13-month cohort retention, `NTILE(5)` RFM segmentation, country concentration, SKU Pareto 80/20) with exported CSVs in `outputs/sql_results/`
- `notebooks/` — 2 executed Jupyter notebooks covering live EDA, cohort/RFM/Pareto analysis, and temporal ML + SHAP explainability
- `bi_pack/` — 15 Power BI DAX measures, 12 Tableau `FIXED` LOD expressions, and 6-table star-schema data dictionary
- `dashboard/Ecommerce_Cohort_RFM_CLV_Dashboard.html` — Interactive dark-teal executive dashboard and 90-day retention ROI simulator
- `presentation/Ecommerce_Cohort_RFM_CLV_Deck.pptx` — 9-slide executive presentation deck

## How to Run
```bash
pip install -r requirements.txt
python src/pipeline.py
python -m pytest tests -q
```
Or using `Makefile`: `make run`, `make test`, `make clean`.

## Scope & Limitations
- **Partial Final Month:** December 2011 ends on December 9, 2011; monthly comparisons should account for partial-month volume.
- **Anonymous Transactions:** `132,220` rows without `CustomerID` are excluded from customer-level cohort, RFM, and CLV modeling.
- **Single-Year Horizon:** Because the dataset spans roughly 12 months (`2010-12` to `2011-12`), CLV modeling targets a 90-day post-cutoff spend window (`2011-09-10` to `2011-12-09`) rather than multi-year lifetime value.
