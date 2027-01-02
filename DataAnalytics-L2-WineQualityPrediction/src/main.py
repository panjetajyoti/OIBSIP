from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "wine_quality.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    df = pd.read_csv(DATA_FILE)
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nQuality score distribution:\n", df["quality"].value_counts().sort_index())

    # 1. Quality distribution
    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="quality", palette="mako")
    plt.title("Original Wine Quality Score Distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_quality_distribution.png", dpi=150)
    plt.close()

    # 2. Correlation heatmap
    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Chemical Feature Correlation Heatmap - Wine Quality")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Feature engineering: 3-class binning (low / medium / high)
    df["quality_group"] = pd.cut(
        df["quality"], bins=[0, 4, 6, 10], labels=["low", "medium", "high"]
    )
    print("\nBinned quality distribution:\n", df["quality_group"].value_counts())

    X = df.drop(columns=["quality", "quality_group"])
    y = df["quality_group"]

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "SGD": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SGDClassifier(random_state=42, max_iter=1000, class_weight="balanced")),
        ]),
        "SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(random_state=42, class_weight="balanced")),
        ]),
    }

    labels = ["low", "medium", "high"]
    comparison = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        comparison.append({"Model": name, "Accuracy": round(acc, 4)})
        print(f"\n=== {name} (Accuracy: {acc:.4f}) ===")
        print(classification_report(y_test, preds, labels=labels, zero_division=0))

        cm = confusion_matrix(y_test, preds, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(f"{name}\nAcc: {acc:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_confusion_matrices.png", dpi=150)
    plt.close()

    comp_df = pd.DataFrame(comparison).sort_values(by="Accuracy", ascending=False)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\nModel Comparison:\n", comp_df.to_string(index=False))

    # 4. Random Forest Feature Importance
    rf_model = models["RandomForest"]
    fi_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)
    fi_df.to_csv(OUT_DIR / "rf_feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5.5))
    sns.barplot(data=fi_df, x="Importance", y="Feature", palette="crest")
    plt.title("Random Forest Feature Importance - Wine Quality")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_rf_feature_importance.png", dpi=150)
    plt.close()

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()