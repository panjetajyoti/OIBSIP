# Wine Quality Prediction (OIBSIP - Level 2, Task 2)

## Objective
Train and compare multiple classification models (`RandomForestClassifier`, `SGDClassifier`, and `SVC`) to predict red wine quality based on physicochemical properties from the UCI Wine Quality dataset.

## Folder Structure
```text
DataAnalytics-L2-WineQualityPrediction/
├── data/
│   ├── download_data.py
│   └── wine_quality.csv
├── outputs/
│   ├── 01_quality_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_confusion_matrices.png
│   ├── 04_rf_feature_importance.png
│   ├── model_comparison.csv
│   └── rf_feature_importance.csv
├── src/
│   └── main.py
└── README.md
```

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (`RandomForestClassifier`, `SGDClassifier`, `SVC`, `StandardScaler`, `Pipeline`)
- Matplotlib, Seaborn

## Methodology
- Inspected original quality scores and addressed class imbalance using `class_weight="balanced"` and stratified 80/20 train/test split.
- Binned quality scores into 3 classes: `low` (≤ 4), `medium` (5–6), and `high` (≥ 7).
- Scaled features via `StandardScaler` inside scikit-learn pipelines for SGD and SVC.

## How to Run
```bash
python data/download_data.py
python src/main.py
```

## Key Outputs
- **EDA**: Quality score distribution (`01_quality_distribution.png`) and chemical feature correlation heatmap (`02_correlation_heatmap.png`).
- **Model Evaluation**: Side-by-side confusion matrices (`03_confusion_matrices.png`) and accuracy comparison table (`model_comparison.csv`).
- **Feature Importance**: Random Forest feature importance chart (`04_rf_feature_importance.png`) and values (`rf_feature_importance.csv`).