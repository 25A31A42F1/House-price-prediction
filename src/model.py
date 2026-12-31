"""Model training, evaluation (INR), and permutation importance."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    if scale_numeric:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str = "Price",
    random_state: int = 42,
) -> dict:
    """Train Linear Regression & Random Forest, evaluate in INR, and rank top 3 features."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    # 1. Linear Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train, scale_numeric=True)),
            ("model", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)

    lr_metrics = {
        "MAE": float(mean_absolute_error(y_test, lr_preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, lr_preds))),
        "R2": float(r2_score(y_test, lr_preds)),
    }

    # 2. Random Forest (Stretch Goal)
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train, scale_numeric=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)

    rf_metrics = {
        "MAE": float(mean_absolute_error(y_test, rf_preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, rf_preds))),
        "R2": float(r2_score(y_test, rf_preds)),
    }

    # 3. Permutation Importance (Top 3 Features)
    perm = permutation_importance(
        lr_pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="neg_mean_absolute_error",
    )
    importance_df = (
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "Importance": perm.importances_mean,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "lr_model": lr_pipeline,
        "rf_model": rf_pipeline,
        "lr_metrics": lr_metrics,
        "rf_metrics": rf_metrics,
        "top_features": importance_df.head(3),
        "all_features": importance_df,
        "feature_columns": X.columns.tolist(),
        "X_sample": X,
        "y_sample": y,
    }
