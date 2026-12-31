# Week 1 — Predict House Prices

A beginner-friendly machine-learning project for exploring Indian house-price data, training a Linear Regression model, and comparing it with a Random Forest model.

## Assignment checklist
- [x] Load and clean a public housing dataset
- [x] Explore the data with 3 charts
- [x] Train Linear Regression
- [x] Report prediction error in Indian rupees (MAE and RMSE)
- [x] Explain the 3 most influential features using permutation importance
- [x] Stretch: compare a tree-based Random Forest model

## Important dataset note
The linked public dataset contains Indian multi-city property records. It is **not Jaipur-only**, so this project is a general Indian-market demonstration and should not be presented as a Jaipur-specific valuation model. The source labels the target column `Price` but does not clearly state its currency unit. To match the assignment, this project formats the reported errors with ₹ and assumes the values are INR; verify the unit with the dataset publisher before interpreting the numbers as real market prices.

## Dataset
Source repository: https://github.com/riyasingla121/house-price-prediction-eda  
Direct CSV: https://raw.githubusercontent.com/riyasingla121/house-price-prediction-eda/main/Indian_House_Price_Dataset.csv

The notebook downloads the CSV automatically when run with an internet connection. You can also save the CSV in the project folder as `Indian_House_Price_Dataset.csv`.

## Run it
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Run either:
   - `jupyter notebook` and open `House_Price_Prediction_Week1.ipynb`, or
   - `python house_price_prediction.py`

Charts and model results are saved in the `outputs/` folder.

## What the project does
1. Loads the data and checks missing values and duplicate rows.
2. Removes duplicate records and fills missing numeric/categorical values.
3. Creates three exploratory charts:
   - House-price distribution
   - Property size vs. price
   - Numeric-feature correlation heatmap
4. Splits the data into training and testing sets.
5. Uses one-hot encoding for categorical columns and trains Linear Regression.
6. Reports Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) in rupees.
7. Uses permutation importance to identify the three most influential input features.
8. Trains a Random Forest Regressor and compares its MAE with Linear Regression.

## Interpret results carefully
- MAE is the average absolute difference between predicted and actual prices.
- RMSE gives larger errors more weight than MAE.
- Feature importance describes how useful a feature was to this model on this dataset. It does not prove that the feature causes a price change.
- This is an educational project, not a professional property valuation tool.

## Credit
Dataset by the maintainers of the linked public repository. See the source repository for its license and attribution terms. This project code is prepared as a learning template; review and understand it before submitting or publishing it.
