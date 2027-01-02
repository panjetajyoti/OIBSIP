from pathlib import Path
from sklearn.datasets import fetch_california_housing

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "house_prices.csv"

def main():
    print("Downloading Housing dataset (California Housing via scikit-learn)...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.rename(columns={"MedHouseVal": "price"}, inplace=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()