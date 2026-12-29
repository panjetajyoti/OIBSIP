# Customer Segmentation using K-Means Clustering (OIBSIP - Level 1, Task 2)

## Overview
Segmented mall customers into 5 distinct groups based on their **Annual Income** and **Spending Score** using K-Means clustering.

## Tools & Libraries
- Python, Pandas, Matplotlib, Scikit-learn (KMeans, StandardScaler)

## Project Structure
- `data/Mall_Customers.csv` — Raw dataset (200 customers)
- `data/Mall_Customers_Segmented.csv` — Dataset with assigned cluster labels
- `src/customer_segmentation.py` — Data loading, scaling, Elbow Method, K-Means clustering, and plotting
- `outputs/elbow_method.png` — Optimal cluster selection (k=5)
- `outputs/customer_clusters.png` — Final customer clusters scatter plot

## How to Run
```bash
python download_data.py
python src/customer_segmentation.py