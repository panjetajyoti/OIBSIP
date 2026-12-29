import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
df = pd.read_csv("data/Mall_Customers.csv")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# 2. Rename columns for easier handling
df.columns = ["CustomerID", "Gender", "Age", "Annual_Income", "Spending_Score"]

# 3. Select features for clustering
X = df[["Annual_Income", "Spending_Score"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow Method to find optimal clusters
os.makedirs("outputs", exist_ok=True)
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.savefig("outputs/elbow_method.png", dpi=150, bbox_inches="tight")
plt.close()

# 5. Fit K-Means with k=5
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Plot clusters
plt.figure(figsize=(8, 5))
for c in range(5):
    subset = df[df["Cluster"] == c]
    plt.scatter(subset["Annual_Income"], subset["Spending_Score"], label=f"Cluster {c}", s=50)

plt.title("Customer Segmentation (K-Means)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.savefig("outputs/customer_clusters.png", dpi=150, bbox_inches="tight")
plt.close()

# 7. Save segmented data & summary
df.to_csv("data/Mall_Customers_Segmented.csv", index=False)
print("\nCluster Summary (Average values):")
print(df.groupby("Cluster")[["Age", "Annual_Income", "Spending_Score"]].mean().round(1))
print("\nDone! Charts saved in 'outputs/' folder.")