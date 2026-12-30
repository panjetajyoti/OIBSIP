import os
import pandas as pd
import numpy as np

# 1. Ensure 'data' folder exists
os.makedirs("data", exist_ok=True)

# 2. Generate a realistic messy dataset for Data Cleaning practice
np.random.seed(42)

data = {
    "id": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 102, 105],
    "name": [
        "  Rahul Sharma ", "Priya Verma", np.nan, "amit kumar", "Sneha Patel  ",
        "Vikram Singh", "Neha Gupta", np.nan, "Rohan Das", "Anjali Mehta",
        "Priya Verma", "Sneha Patel  "
    ],
    "city": [
        "delhi", "Mumbai ", "BANGALORE", "delhi", "mumbai",
        "Kolkata", "  chennai", "Bangalore", "KOLKATA", "Delhi ",
        "Mumbai ", "mumbai"
    ],
    "age": [25, 30, np.nan, 22, 28, -5, 35, 29, 250, 27, 30, 28],
    "salary": [
        50000, 62000, 58000, np.nan, 75000,
        48000, 0, 69000, 52000, np.nan,
        62000, 75000
    ],
    "join_date": [
        "2023-01-15", "2022/05/20", "invalid_date", "2024-03-10", "2021-11-01",
        "2023-07-22", np.nan, "2022-09-14", "2024-01-05", "2023-06-30",
        "2022/05/20", "2021-11-01"
    ]
}

df = pd.DataFrame(data)

# 3. Save raw dataset into data/ folder
output_path = os.path.join("data", "raw_data.csv")
df.to_csv(output_path, index=False)

print(f"Dataset successfully created at: {output_path}")
print(f"Shape: {df.shape}")