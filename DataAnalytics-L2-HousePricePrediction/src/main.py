from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "house_prices.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    df = pd.read_csv(DATA_FILE)
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nDescriptive stats:\n", df.describe().T.round(3))

    # 1. Target distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["price"], bins=40, kde=True, color="steelblue")
    plt.title("Distribution of House Prices (MedHouseVal)")
    plt.xlabel("Price ($100k units)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_price_distribution.png", dpi=150)
    plt.close()

    # 2. Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap - House Prices")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Train/test split (80/20)
    X = df.drop(columns=["price"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Models (Linear Regression + Bonus Ridge & Lasso)
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01),
    }

    results = []
    best_model = None
    best_pred = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, preds)
        results.append({"Model": name, "MSE": round(mse, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)})
        if name == "LinearRegression":
            best_model = model
            best_pred = preds

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\nModel Comparison:\n", res_df.to_string(index=False))

    # 5. Actual vs Predicted scatter plot
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_pred, alpha=0.35, color="teal", s=15)
    lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit")
    plt.xlabel("Actual Price ($100k)")
    plt.ylabel("Predicted Price ($100k)")
    plt.title("Actual vs Predicted House Prices (Linear Regression)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_actual_vs_predicted.png", dpi=150)
    plt.close()

    # 6. Residual plot
    residuals = y_test - best_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(best_pred, residuals, alpha=0.35, color="purple", s=15)
    plt.axhline(0, color="red", linestyle="--", linewidth=1.2)
    plt.xlabel("Predicted Price ($100k)")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Residual Plot - Linear Regression")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_residual_plot.png", dpi=150)
    plt.close()

    # 7. Coefficient analysis
    coef_df = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": best_model.coef_,
    }).sort_values(by="Coefficient", ascending=False)
    coef_df.to_csv(OUT_DIR / "coefficients.csv", index=False)
    print("\nLinear Regression Coefficients:\n", coef_df.to_string(index=False))

    plt.figure(figsize=(8, 5))
    sns.barplot(data=coef_df, x="Coefficient", y="Feature", palette="viridis")
    plt.title("Feature Coefficients - Linear Regression")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_coefficients.png", dpi=150)
    plt.close()

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()