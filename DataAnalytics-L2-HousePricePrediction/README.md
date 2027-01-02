# Predicting House Prices with Linear Regression (OIBSIP - Level 2, Task 1)

## Objective
Build and evaluate a regression pipeline to predict median house prices using the California Housing dataset, covering EDA, correlation analysis, linear and regularised regression models, residual diagnostics, and coefficient interpretation.

## Folder Structure
```text
DataAnalytics-L2-HousePricePrediction/
├── data/
│   ├── download_data.py
│   └── house_prices.csv
├── outputs/
│   ├── 01_price_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_actual_vs_predicted.png
│   ├── 04_residual_plot.png
│   ├── 05_coefficients.png
│   ├── coefficients.csv
│   └── model_comparison.csv
├── src/
│   └── main.py
└── README.md
```

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (`LinearRegression`, `Ridge`, `Lasso`)
- Matplotlib, Seaborn

## How to Run
```bash
python data/download_data.py
python src/main.py
```

## Key Outputs
- **Price Distribution (`01_price_distribution.png`)** & **Correlation Heatmap (`02_correlation_heatmap.png`)**
- **Model Comparison (`model_comparison.csv`)**: Compares Linear Regression against Ridge and Lasso using MSE, RMSE, and R² score.
- **Diagnostics**: Actual vs. Predicted scatter plot (`03_actual_vs_predicted.png`) and Residual plot (`04_residual_plot.png`).
- **Feature Impact**: Feature coefficients saved in `coefficients.csv` and plotted in `05_coefficients.png`.