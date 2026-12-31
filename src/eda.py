"""Exploratory Data Analysis chart generator."""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_eda_charts(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs",
    target_col: str = "Price",
) -> list[str]:
    """Generate and save the 3 required EDA charts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    sns.set_theme(style="whitegrid")

    # 1. House-price distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[target_col], kde=True, bins=30, ax=ax, color="#2563eb")
    ax.set_title("House Price Distribution")
    ax.set_xlabel("Price (INR)")
    ax.set_ylabel("Number of Properties")
    p1 = out_path / "01_price_distribution.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Property size vs. price
    size_candidates = [c for c in df.columns if any(k in c.lower() for k in ["sqft", "area", "size"])]
    numeric_cols = df.select_dtypes(include="number").columns.drop(target_col, errors="ignore").tolist()
    x_col = size_candidates[0] if size_candidates else (numeric_cols[0] if numeric_cols else None)

    if x_col:
        fig, ax = plt.subplots(figsize=(8, 5))
        hue_col = "City" if "City" in df.columns else None
        sns.scatterplot(data=df, x=x_col, y=target_col, hue=hue_col, alpha=0.65, ax=ax)
        ax.set_title(f"{x_col} vs. House Price")
        ax.set_xlabel(x_col)
        ax.set_ylabel("Price (INR)")
        p2 = out_path / "02_size_vs_price.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p2))

    # 3. Numeric-feature correlation heatmap
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(num_df.corr(), annot=False, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation Heatmap — Numeric Features")
        p3 = out_path / "03_correlation_heatmap.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p3))

    return saved_paths
