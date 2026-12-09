# Nassau Candy Intelligence
## Factory Reallocation & Shipping Optimization Decision-Support System

This project includes a Jupyter notebook, source dataset, and interactive Streamlit dashboard.

## Run on Windows (CMD)

From the extracted project root:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run dashboard\app.py
```

## Dashboard modules

1. **Executive Dashboard** — dynamic KPI cards and sales/profit charts.
2. **Data Explorer** — global feature add/remove, categorical and numeric filters, custom chart builder, data and chart CSV exports.
3. **Business Analytics** — product profitability, Pareto analysis, customer clustering, correlations, IQR outlier screening and monthly trends.
4. **Machine Learning Lab** — regression model, R²/MAE/RMSE, permutation importance, leave-one-feature-out model comparisons and Isolation Forest anomaly screening.
5. **Factory Optimization** — product-to-factory mapping, editable factory capacity and cost assumptions, reallocation what-if and scenario comparisons.
6. **Shipping Intelligence** — shipping-mode summaries, factory location map, date-quality audit and user-input shipping cost scenario.
7. **AI Business Analyst** — local rule-based natural-language data queries; no external LLM credentials required.
8. **Reports & Exports** — filtered data, numerical summary and PDF report.

## Feature selection

The sidebar's **Feature selection** control allows the user to add/remove available columns from the analytical view. It does not modify or delete the original CSV. All page outputs use the selected feature set and global filters.

## Important data limitations

- The supplied data contains 10,194 order-line records and includes product, customer, geography, sales, units, gross profit, cost, order date, ship date and ship mode.
- Factory-to-product mapping and factory reference coordinates are provided as project assumptions.
- The source does not provide verified factory production capacity, factory-specific production cost, carrier rates, or customer latitude/longitude. These are editable scenario inputs or unavailable; the dashboard does not fabricate them.
- The inspected order/ship date values yield suspicious 904–1,642 day derived lead times and conflict with order-ID year patterns. Shipping-time prediction is therefore not enabled. Validate the source dates before operational interpretation.
- Factory coordinates support a factory reference map only. Customer routes and road distances are not inferred.
- The factory simulator's cost outputs are estimates based only on user-entered per-unit cost assumptions and historical units. They are not verified savings or proof of optimal allocation.
- The local AI Business Analyst uses explicit query rules. It is not a generative LLM and does not send data to an external service.
- ML metrics depend on the selected target, features and random split. Avoid target leakage (for example, using Sales and Cost to predict Gross Profit may reconstruct an accounting formula).

## Project structure

```text
Nassau_Candy_Optimization_Project/
├── dataset/
│   └── Nassau Candy Distributor.csv
├── notebooks/
│   └── Nassau_Candy_End_to_End.ipynb
├── outputs/
├── dashboard/
│   └── app.py
├── README.md
└── requirements.txt
```
