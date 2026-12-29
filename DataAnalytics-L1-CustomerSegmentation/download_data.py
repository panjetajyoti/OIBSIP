import os
import pandas as pd

os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"

df = pd.read_csv(url)
df.to_csv("data/Mall_Customers.csv", index=False)
print("Saved! Shape:", df.shape)