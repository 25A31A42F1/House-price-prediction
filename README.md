# Week 1 — Indian House Price Prediction Dashboard

A beginner-friendly, modular machine-learning project for exploring Indian house-price data, training a **Linear Regression** model, comparing it with a **Random Forest** model, and serving live predictions via **Streamlit**.

## Live Demo
> Add your deployed Streamlit Community Cloud link here after deploying:  
> **Live App:** `https://your-app-name.streamlit.app`

## Assignment Checklist
- [x] Load and clean a public housing dataset (`src/data_loader.py`)
- [x] Explore the data with 3 charts (`src/eda.py`)
- [x] Train Linear Regression and report MAE & RMSE in INR (`src/model.py`)
- [x] Explain the 3 most important features using permutation importance (`src/model.py`)
- [x] Stretch goal: compare with a tree-based Random Forest model (`src/model.py`)
- [x] Original feature: interactive Streamlit app (`app.py`) with **±1 MAE price confidence range**

## Project Structure
```text
house-price-prediction-week1/
├── app.py                   # Interactive Streamlit web dashboard
├── run_pipeline.py          # CLI script to generate charts & model metrics
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Dataset download, deduplication & imputation
│   ├── eda.py               # Generates the 3 required EDA charts
│   ├── model.py             # Linear Regression, Random Forest & feature importance
│   └── utils.py             # Indian Rupee (Cr/L) formatting helper
├── outputs/                 # Generated charts and model_comparison.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset
- **Source repository:** https://github.com/riyasingla121/house-price-prediction-eda
- **Direct CSV:** https://raw.githubusercontent.com/riyasingla121/house-price-prediction-eda/main/Indian_House_Price_Dataset.csv
- **Note:** This is a multi-city Indian housing dataset. The source labels the target column `Price` without explicitly specifying the currency unit; this project formats values in INR (`₹`) to match the assignment.

## Installation & Running Locally
```bash
pip install -r requirements.txt
```

**Option 1 — Run the interactive Streamlit app:**
```bash
streamlit run app.py
```

**Option 2 — Run the CLI pipeline to generate charts and CSV results:**
```bash
python run_pipeline.py
```

## Screenshots / Charts
After running `python run_pipeline.py` and committing the `outputs/` folder, the charts will render below:

![Price Distribution](outputs/01_price_distribution.png)
![Size vs Price](outputs/02_size_vs_price.png)
![Correlation Heatmap](outputs/03_correlation_heatmap.png)

## Recommended Commit History (6+ Commits)
1. `chore: add clean .gitignore and requirements.txt`
2. `feat: add modular data_loader and INR formatting utils`
3. `feat: add EDA module generating 3 housing charts`
4. `feat: add Linear Regression and Random Forest pipeline`
5. `feat: add Streamlit web app with MAE price confidence range`
6. `docs: update README with project structure, charts, and demo link`
