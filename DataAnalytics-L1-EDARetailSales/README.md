# Exploratory Data Analysis (EDA) on Retail Sales Data

**Internship:** Oasis Infobyte (`OIBSIP`) — Data Analytics  
**Level / Task:** Level 1, Task 1 (`DataAnalytics-L1-EDARetailSales`)  
**Author:** Jyoti  
**Dataset Source:** Retail Sales Dataset (`retail_sales_dataset.csv` from Kaggle — [mohammadtalib786/retail-sales-dataset](https://www.kaggle.com/datasets/mohammadtalib786/retail-sales-dataset/versions/1))

## Project Structure
```text
DataAnalytics-L1-EDARetailSales/
├── README.md
├── data/
│   ├── retail_sales_dataset.csv
│   └── retail_sales_cleaned.csv
├── src/
│   ├── data_cleaning.py
│   └── eda_retail_sales.py
└── outputs/
    ├── cleaning_report.txt
    ├── kpi_summary.txt
    ├── descriptive_stats.csv
    ├── monthly_sales_trend_2023.png
    ├── revenue_by_category.png
    ├── aov_by_age_group.png
    ├── revenue_category_gender.png
    └── correlation_heatmap.png
```

## How to Run
```bash
pip install pandas matplotlib seaborn
python src/data_cleaning.py
python src/eda_retail_sales.py
```

## Data Cleaning & Validation Audit
- Loaded **1,000 rows × 9 columns** (`2023-01-01` to `2024-01-01`) and produced **1,000 rows × 14 columns** after feature engineering.
- Found **0 missing values**, **0 duplicate rows**, **0 duplicate `Transaction ID` values**, and **0 `Quantity × Price per Unit != Total Amount` mismatches**.
- Converted `Date` to `datetime`, added `Year`, `YearMonth`, `Month`, `Day of Week`, and `Age Group` (`18-25`, `26-35`, `36-45`, `46-55`, `56-64`).
- Separated the **2 records on `2024-01-01`** (Revenue: `1,530`) from the `2023` monthly trend (`998` records) using `YearMonth` instead of only `Month` so January `2023` stays accurate.

## Key Metrics (Unitless — Currency Not Specified in CSV)
- **Total Revenue (All 1,000 orders):** `456,000` (`2023`: `454,470` | `2024-01-01`: `1,530`)
- **Total Quantity Sold:** `2,514` units
- **Average Order Value (Mean):** `456.00` | **Median Order Value:** `135.00` (right-skewed distribution driven by high-price tiers of `300` and `500`)

## Key Findings & Recommendations
1. **Seasonality (2023 Full Year):** May (`2023-05`) recorded the highest revenue at `53,150`, while September (`2023-09`) was the lowest at `23,620`. Targeted seasonal promotions ahead of slower months like September can help smooth revenue dips.
2. **Product Category Balance:** Revenue is spread evenly across categories — **Electronics** leads total revenue (`156,905` / `34.41%`, `342` orders), **Clothing** leads volume (`351` orders, `155,580` / `34.12%`), and **Beauty** has the highest average order value (`467.48`, `143,515` / `31.47%`). Bundling high-AOV Beauty items with frequent Clothing orders is a practical cross-sell lever.
3. **Gender Split:** Female customers contributed `510` orders (`232,840`, `51.06%`, avg `456.55`) and Male customers contributed `490` orders (`223,160`, `48.94%`, avg `455.43`) — virtually identical average spend.
4. **Age Group Behaviour:** Ages **`46-55`** generated the most revenue (`100,690` across `229` orders), whereas **`18-25`** had the highest average order value (`500.30` across `169` orders) and **`56-64`** had the lowest (`412.36`). Focus loyalty perks on `46-55` for volume and premium offers on `18-25` for ticket size.
5. **Correlation Drivers:** `Total Amount` correlates strongly with `Price per Unit` (`0.852`), moderately with `Quantity` (`0.374`), and very weakly with `Age` (`-0.061`). Unit pricing drives revenue far more than customer age alone.

## Generated Visuals
![Monthly Sales Trend 2023](outputs/monthly_sales_trend_2023.png)
![Total Revenue by Product Category](outputs/revenue_by_category.png)
![Average Order Value by Age Group](outputs/aov_by_age_group.png)
![Category Revenue by Gender](outputs/revenue_category_gender.png)
![Correlation Heatmap](outputs/correlation_heatmap.png)

## Tools Used
- Python (`pandas`, `matplotlib`, `seaborn`)
- VS Code & Git/GitHub