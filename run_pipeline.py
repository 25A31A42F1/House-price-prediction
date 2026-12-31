"""CLI entry point to clean data, generate 3 EDA charts, train models, and save results."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_raw_data, clean_data
from src.eda import generate_eda_charts
from src.model import train_and_evaluate
from src.utils import format_inr

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    print("1. Loading dataset...")
    raw_df = load_raw_data()
    df, report = clean_data(raw_df)
    print(f"   Initial rows: {report['initial_rows']}")
    print(f"   Duplicates removed: {report['duplicates_removed']}")
    print(f"   Missing values filled: {report['missing_before']}")
    print(f"   Final clean rows: {report['final_rows']}")

    print("\n2. Generating 3 exploratory charts...")
    charts = generate_eda_charts(df, output_dir=OUTPUT_DIR)
    for c in charts:
        print(f"   Saved: {c}")

    print("\n3. Training Linear Regression & Random Forest...")
    results = train_and_evaluate(df)

    print("\n--- Linear Regression ---")
    print(f"MAE:  {format_inr(results['lr_metrics']['MAE'])}")
    print(f"RMSE: {format_inr(results['lr_metrics']['RMSE'])}")
    print(f"R²:   {results['lr_metrics']['R2']:.3f}")

    print("\n--- Random Forest (Stretch Goal) ---")
    print(f"MAE:  {format_inr(results['rf_metrics']['MAE'])}")
    print(f"RMSE: {format_inr(results['rf_metrics']['RMSE'])}")
    print(f"R²:   {results['rf_metrics']['R2']:.3f}")

    print("\n--- Top 3 Most Important Features (Permutation Importance) ---")
    for _, row in results["top_features"].iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")

    # Save top-3 features chart
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=results["top_features"], x="Importance", y="Feature", ax=ax, color="#7c3aed")
    ax.set_title("Top 3 Features — Linear Regression (Permutation Importance)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_top_3_features.png", dpi=150)
    plt.close(fig)

    # Save comparison CSV
    comparison = pd.DataFrame(
        [
            {"Model": "Linear Regression", **results["lr_metrics"]},
            {"Model": "Random Forest", **results["rf_metrics"]},
        ]
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print(f"\nAll outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
