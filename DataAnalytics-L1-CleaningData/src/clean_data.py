import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Ensure folders exist
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 2. Load raw data
df = pd.read_csv("data/raw_data.csv")
print("=== RAW DATA ===")
print(df)
print("\nRaw Shape:", df.shape)
print("\nMissing Values (Before):\n", df.isnull().sum())

missing_before = df.isnull().sum()
duplicates_count = df.duplicated().sum()

# 3. Remove duplicate rows
df = df.drop_duplicates().copy()

# 4. Clean text columns (strip extra spaces & fix casing)
df["name"] = df["name"].fillna("Unknown").astype(str).str.strip().str.title()
df["city"] = df["city"].fillna("Unknown").astype(str).str.strip().str.title()

# 5. Fix invalid age values (< 18 or > 100 -> NaN, then fill with median)
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df.loc[(df["age"] < 18) | (df["age"] > 100), "age"] = np.nan
df["age"] = df["age"].fillna(df["age"].median()).astype(int)

# 6. Fix invalid salary values (<= 0 -> NaN, then fill with median)
df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
df.loc[df["salary"] <= 0, "salary"] = np.nan
df["salary"] = df["salary"].fillna(df["salary"].median())

# 7. Standardize join_date (convert invalid dates to NaT, format cleanly)
df["join_date"] = pd.to_datetime(df["join_date"], errors="coerce", format="mixed")
df["join_date"] = df["join_date"].dt.strftime("%Y-%m-%d").fillna("Unknown")

# 8. Reset index
df = df.reset_index(drop=True)

print("\n=== CLEANED DATA ===")
print(df)
print("\nCleaned Shape:", df.shape)
print("\nMissing Values (After):\n", df.isnull().sum())

# 9. Save cleaned dataset
cleaned_path = os.path.join("data", "cleaned_data.csv")
df.to_csv(cleaned_path, index=False)

# 10. Save cleaning report
report_path = os.path.join("outputs", "cleaning_report.txt")
with open(report_path, "w") as f:
    f.write("DATA CLEANING REPORT\n")
    f.write("====================\n")
    f.write(f"Original Rows: {12}\n")
    f.write(f"Duplicate Rows Removed: {duplicates_count}\n")
    f.write(f"Final Cleaned Rows: {df.shape[0]}\n")
    f.write("\nMissing Values Before Cleaning:\n")
    f.write(missing_before.to_string())
    f.write("\n\nMissing Values After Cleaning:\n")
    f.write(df.isnull().sum().to_string())

# 11. Plot Missing Values: Before vs After
missing_after = df.isnull().sum()
plot_df = pd.DataFrame({"Before": missing_before, "After": missing_after})
plot_df.plot(kind="bar", figsize=(8, 4), color=["#e74c3c", "#2ecc71"])
plt.title("Missing Values: Before vs After Cleaning")
plt.ylabel("Count")
plt.xticks(rotation=30)
plt.tight_layout()
chart_path = os.path.join("outputs", "missing_values_comparison.png")
plt.savefig(chart_path, dpi=150)

print(f"\nSaved: {cleaned_path}")
print(f"Saved: {report_path}")
print(f"Saved: {chart_path}")