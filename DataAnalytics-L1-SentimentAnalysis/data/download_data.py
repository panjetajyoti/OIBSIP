import os
import pandas as pd
import urllib.request

# Ensure script saves files in the same 'data' directory where it lives
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(DATA_DIR, "sentiment_data.csv")

# Public raw CSV URL for Sentiment Analysis (Twitter/Product reviews dataset)
DATASET_URL = "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv"

def download_dataset():
    print("Downloading sentiment analysis dataset...")
    try:
        # Download the CSV directly into data/
        raw_path = os.path.join(DATA_DIR, "raw_tweets.csv")
        urllib.request.urlretrieve(DATASET_URL, raw_path)

        # Load and standardize column names
        df = pd.read_csv(raw_path)
        
        # Keep only text and label columns, rename clearly
        if "tweet" in df.columns and "label" in df.columns:
            df = df[["tweet", "label"]].rename(columns={"tweet": "text", "label": "sentiment"})
            # Map 0 -> Positive/Non-hate, 1 -> Negative/Hate (or keep numeric + text label)
            df["sentiment_label"] = df["sentiment"].map({0: "Positive", 1: "Negative"})
        
        # Save clean copy
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Success! Dataset saved to: {OUTPUT_FILE}")
        print(f"Shape: {df.shape}")
        print("\nClass distribution:")
        print(df["sentiment_label"].value_counts())
        print("\nFirst 5 rows:")
        print(df.head())

        # Remove temporary raw file to keep folder clean
        if os.path.exists(raw_path):
            os.remove(raw_path)

    except Exception as e:
        print(f"Download failed from GitHub URL: {e}")
        print("Trying NLTK movie_reviews fallback...")
        download_nltk_fallback()

def download_nltk_fallback():
    import nltk
    from nltk.corpus import movie_reviews
    import random

    nltk.download("movie_reviews", quiet=True)
    docs = []
    for category in movie_reviews.categories():
        for fileid in movie_reviews.fileids(category):
            text = " ".join(movie_reviews.words(fileid))
            sentiment = 1 if category == "pos" else 0
            label = "Positive" if category == "pos" else "Negative"
            docs.append({"text": text, "sentiment": sentiment, "sentiment_label": label})

    random.shuffle(docs)
    df = pd.DataFrame(docs)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Success! Fallback NLTK dataset saved to: {OUTPUT_FILE}")
    print(f"Shape: {df.shape}")
    print("\nClass distribution:")
    print(df["sentiment_label"].value_counts())

if __name__ == "__main__":
    download_dataset()