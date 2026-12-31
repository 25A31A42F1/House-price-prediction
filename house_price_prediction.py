"""
Week 1: Predict House Prices
Loads a public Indian multi-city housing dataset, explores it, and compares
Linear Regression with Random Forest. Prices are evaluated in INR.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_URL = (
    "https://raw.githubusercontent.com/riyasingla121/"
    "house-price-prediction-eda/main/Indian_House_Price_Dataset.csv"
)
LOCAL_CSV = PROJECT_DIR / "Indian_House_Price_Dataset.csv"
TARGET = "Price"
RANDOM_STATE = 42


def load_data():
    """Read local CSV if present; otherwise download from the public source."""
    if LOCAL_CSV.exists():
        data = pd.read_csv(LOCAL_CSV)
    else:
        print("Downloading public dataset...")
        data = pd.read_csv(DATA_URL)
        data.to_csv(LOCAL_CSV, index=False)
    return data


def main():
    # 1. Load and inspect
    df = load_data()
    print("\nFirst five rows:\n", df.head())
    print("\nDataset shape:", df.shape)
    print("\nMissing values before cleaning:\n", df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    # 2. Clean data
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=[TARGET])
    if "Property_ID" in df.columns:
        df = df.drop(columns=["Property_ID"])

    # Keep target numeric and remove impossible/non-positive target rows.
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]

    # 3. Three exploratory charts
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET], bins=30, kde=True)
    plt.title("Distribution of House Prices")
    plt.xlabel("Price (INR)")
    plt.ylabel("Number of properties")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_price_distribution.png", dpi=150)
    plt.close()

    if "Size_sqft" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=df, x="Size_sqft", y=TARGET, hue="City", alpha=0.65)
        plt.title("Property Size vs. House Price")
        plt.xlabel("Property size (sq. ft.)")
        plt.ylabel("Price (INR)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "02_size_vs_price.png", dpi=150)
        plt.close()

    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(11, 8))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Correlation Heatmap — Numeric Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close()

    # 4. Prepare features and target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include="number").columns.tolist()

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # 5. Linear Regression
    linear_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])
    linear_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_test)

    linear_mae = mean_absolute_error(y_test, linear_predictions)
    linear_rmse = mean_squared_error(y_test, linear_predictions) ** 0.5
    linear_r2 = r2_score(y_test, linear_predictions)

    print("\n--- Linear Regression Results ---")
    print(f"MAE:  ₹{linear_mae:,.0f}")
    print(f"RMSE: ₹{linear_rmse:,.0f}")
    print(f"R²:   {linear_r2:.3f}")

    # 6. Explain top 3 features with permutation importance.
    # This works on original columns, including categorical columns.
    importance = permutation_importance(
        linear_model, X_test, y_test,
        n_repeats=5, random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error"
    )
    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance": importance.importances_mean,
    }).sort_values("importance", ascending=False)

    top_three = importance_df.head(3)
    print("\n--- Top 3 Features (Permutation Importance) ---")
    for _, row in top_three.iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=top_three, x="importance", y="feature")
    plt.title("Top 3 Features — Linear Regression")
    plt.xlabel("Permutation importance (higher = more useful)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_top_3_features.png", dpi=150)
    plt.close()

    # 7. Stretch: tree-based model comparison
    tree_preprocessor = ColumnTransformer(transformers=[
        ("numeric", SimpleImputer(strategy="median"), numeric_cols),
        ("categorical", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols),
    ])
    forest_model = Pipeline(steps=[
        ("preprocessor", tree_preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=250, random_state=RANDOM_STATE, min_samples_leaf=2,
            n_jobs=-1
        )),
    ])
    forest_model.fit(X_train, y_train)
    forest_predictions = forest_model.predict(X_test)
    forest_mae = mean_absolute_error(y_test, forest_predictions)
    forest_rmse = mean_squared_error(y_test, forest_predictions) ** 0.5
    forest_r2 = r2_score(y_test, forest_predictions)

    comparison = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest"],
        "MAE_INR": [linear_mae, forest_mae],
        "RMSE_INR": [linear_rmse, forest_rmse],
        "R2": [linear_r2, forest_r2],
    })
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\n--- Model Comparison ---")
    print(comparison.to_string(index=False, formatters={
        "MAE_INR": "₹{:,.0f}".format,
        "RMSE_INR": "₹{:,.0f}".format,
        "R2": "{:.3f}".format,
    }))
    print(f"\nCharts and results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
