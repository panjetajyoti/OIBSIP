from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "retail_sales_dataset.csv"
CLEAN_PATH = BASE_DIR / "data" / "retail_sales_cleaned.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH)
initial_rows, initial_cols = df.shape

# 1. Strip whitespace on text columns
text_cols = ["Customer ID", "Gender", "Product Category", "Date"]
whitespace_fixes = 0
for col in text_cols:
    stripped = df[col].astype(str).str.strip()
    whitespace_fixes += int((df[col].astype(str) != stripped).sum())
    df[col] = stripped

# 2. Validation checks before dropping anything
missing_total = int(df.isnull().sum().sum())
dup_rows = int(df.duplicated().sum())
dup_tx_ids = int(df["Transaction ID"].duplicated().sum())
calc_mismatches = int((df["Quantity"] * df["Price per Unit"] != df["Total Amount"]).sum())
invalid_numeric = {
    col: int((df[col] <= 0).sum())
    for col in ["Age", "Quantity", "Price per Unit", "Total Amount"]
}

# Remove exact duplicates (if any exist)
df = df.drop_duplicates().copy()

# 3. Type conversion & feature engineering
df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
df["Month"] = df["Date"].dt.month
df["Day of Week"] = df["Date"].dt.day_name()

age_bins = [17, 25, 35, 45, 55, 64]
age_labels = ["18-25", "26-35", "36-45", "46-55", "56-64"]
df["Age Group"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)

# Sort chronologically
df = df.sort_values(["Date", "Transaction ID"]).reset_index(drop=True)

# 4. Save cleaned dataset & audit report
df.to_csv(CLEAN_PATH, index=False)

report_lines = [
    "=== Retail Sales Data Cleaning & Validation Report ===",
    f"Input file: {RAW_PATH.name} ({initial_rows} rows x {initial_cols} cols)",
    f"Output file: {CLEAN_PATH.name} ({df.shape[0]} rows x {df.shape[1]} cols)",
    f"Whitespace trimmed values: {whitespace_fixes}",
    f"Missing values found: {missing_total}",
    f"Duplicate rows removed: {dup_rows}",
    f"Duplicate Transaction IDs: {dup_tx_ids}",
    f"Quantity * Price != Total Amount mismatches: {calc_mismatches}",
    f"Non-positive numeric checks: {invalid_numeric}",
    f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}",
    f"Rows in 2023: {int((df['Year'] == 2023).sum())} | Rows in 2024: {int((df['Year'] == 2024).sum())}",
    f"Gender values: {sorted(df['Gender'].unique().tolist())}",
    f"Product Categories: {sorted(df['Product Category'].unique().tolist())}",
]
(OUT_DIR / "cleaning_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

print("\n".join(report_lines))
print(f"\nSaved cleaned CSV to: {CLEAN_PATH}")