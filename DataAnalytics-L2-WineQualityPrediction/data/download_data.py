from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "wine_quality.csv"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"

def main():
    print("Downloading Wine Quality dataset from UCI repository...")
    df = pd.read_csv(UCI_URL, sep=";")
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()