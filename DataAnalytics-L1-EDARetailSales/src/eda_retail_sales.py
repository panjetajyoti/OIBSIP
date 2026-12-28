from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "retail_sales_dataset.csv"
CLEAN_PATH = BASE_DIR / "data" / "retail_sales_cleaned.csv"
DATA_PATH = CLEAN_PATH if CLEAN_PATH.exists() else RAW_PATH
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load & prepare
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)

age_bins = [17, 25, 35, 45, 55, 64]
age_labels = ["18-25", "26-35", "36-45", "46-55", "56-64"]
df["Age Group"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)

mismatch_count = int((df["Quantity"] * df["Price per Unit"] != df["Total Amount"]).sum())

summary_lines = [
    f"Source file: {DATA_PATH.name}",
    f"Rows: {df.shape[0]} | Columns: {df.shape[1]}",
    f"Missing values: {int(df.isnull().sum().sum())}",
    f"Duplicate rows: {int(df.duplicated().sum())}",
    f"Quantity * Price mismatches: {mismatch_count}",
    f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}",
    f"Total Revenue (All): {df['Total Amount'].sum():,.0f}",
    f"Total Quantity Sold: {df['Quantity'].sum():,.0f}",
    f"Average Order Value (Mean): {df['Total Amount'].mean():,.2f}",
    f"Median Order Value: {df['Total Amount'].median():,.2f}",
]
(OUT_DIR / "kpi_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
df[["Age", "Quantity", "Price per Unit", "Total Amount"]].describe().to_csv(
    OUT_DIR / "descriptive_stats.csv"
)

# 2. Monthly Revenue Trend (2023 full year only)
df_2023 = df[df["Date"].dt.year == 2023]
monthly = df_2023.groupby("YearMonth", as_index=False)["Total Amount"].sum()

plt.figure(figsize=(10, 4.5))
plt.plot(monthly["YearMonth"], monthly["Total Amount"], marker="o", linewidth=2)
plt.xticks(rotation=45, ha="right")
plt.title("Monthly Total Sales Trend (2023 Full Year)")
plt.xlabel("Year-Month")
plt.ylabel("Total Amount")
plt.tight_layout()
plt.savefig(OUT_DIR / "monthly_sales_trend_2023.png", dpi=150)
plt.close()

# 3. Revenue by Product Category
cat_sales = (
    df.groupby("Product Category", as_index=False)["Total Amount"]
    .sum()
    .sort_values("Total Amount", ascending=False)
)
plt.figure(figsize=(7, 4.5))
ax = sns.barplot(data=cat_sales, x="Product Category", y="Total Amount")
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")
plt.title("Total Revenue by Product Category")
plt.tight_layout()
plt.savefig(OUT_DIR / "revenue_by_category.png", dpi=150)
plt.close()

# 4. Average Order Value by Age Group
age_sales = df.groupby("Age Group", observed=False, as_index=False).agg(
    orders=("Transaction ID", "count"),
    total_revenue=("Total Amount", "sum"),
    avg_order=("Total Amount", "mean"),
)
plt.figure(figsize=(8, 4.5))
ax = sns.barplot(data=age_sales, x="Age Group", y="avg_order")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f")
plt.title("Average Order Value by Age Group")
plt.ylabel("Average Total Amount")
plt.tight_layout()
plt.savefig(OUT_DIR / "aov_by_age_group.png", dpi=150)
plt.close()

# 5. Category Revenue by Gender
gen_cat = df.groupby(["Product Category", "Gender"], as_index=False)["Total Amount"].sum()
plt.figure(figsize=(8, 4.5))
sns.barplot(data=gen_cat, x="Product Category", y="Total Amount", hue="Gender")
plt.title("Total Revenue by Product Category and Gender")
plt.tight_layout()
plt.savefig(OUT_DIR / "revenue_category_gender.png", dpi=150)
plt.close()

# 6. Correlation Heatmap
plt.figure(figsize=(6.5, 5))
corr = df[["Age", "Quantity", "Price per Unit", "Total Amount"]].corr()
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Numeric Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

print("\n".join(summary_lines))
print(f"\nAll outputs saved to: {OUT_DIR}")