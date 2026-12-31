"""Streamlit web app for Indian House Price Prediction."""

import pandas as pd
import streamlit as st

from src.data_loader import clean_data, load_raw_data
from src.eda import generate_eda_charts
from src.model import train_and_evaluate
from src.utils import format_inr

st.set_page_config(
    page_title="Indian House Price Predictor",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data(show_spinner="Loading and cleaning housing dataset...")
def get_clean_data():
    raw = load_raw_data()
    return clean_data(raw)


@st.cache_resource(show_spinner="Training Linear Regression & Random Forest models...")
def get_models(df: pd.DataFrame):
    return train_and_evaluate(df)


st.title("🏠 Indian House Price Prediction Dashboard")
st.caption(
    "Week 1 ML Project — Linear Regression vs. Random Forest with Permutation Importance "
    "and MAE-based Price Confidence Range"
)

df, report = get_clean_data()
results = get_models(df)

tab_predict, tab_eda, tab_metrics = st.tabs(
    ["🔮 Predict Price", "📊 Exploratory Charts", "📈 Model Comparison & Features"]
)

with tab_predict:
    st.subheader("Enter House Details")
    model_choice = st.radio(
        "Select Model",
        ["Linear Regression", "Random Forest (Stretch Goal)"],
        horizontal=True,
    )

    X_sample = results["X_sample"]
    user_input = {}
    cols = st.columns(2)

    for idx, col_name in enumerate(results["feature_columns"]):
        with cols[idx % 2]:
            if pd.api.types.is_numeric_dtype(X_sample[col_name]):
                min_v = float(X_sample[col_name].min())
                max_v = float(X_sample[col_name].max())
                med_v = float(X_sample[col_name].median())
                user_input[col_name] = st.number_input(
                    col_name, min_value=min_v, max_value=max_v, value=med_v
                )
            else:
                options = sorted(X_sample[col_name].dropna().astype(str).unique().tolist())
                user_input[col_name] = st.selectbox(col_name, options)

    if st.button("Predict House Price", type="primary"):
        input_df = pd.DataFrame([user_input])
        if model_choice == "Linear Regression":
            selected_model = results["lr_model"]
            mae = results["lr_metrics"]["MAE"]
        else:
            selected_model = results["rf_model"]
            mae = results["rf_metrics"]["MAE"]

        pred = float(selected_model.predict(input_df)[0])
        low_est = max(0.0, pred - mae)
        high_est = pred + mae

        st.success(f"**Estimated Price:** {format_inr(pred)}")
        st.info(
            f"**Estimated Range (±1 MAE):** {format_inr(low_est)} to {format_inr(high_est)}\n\n"
            "*This original feature uses the model's average test error (MAE) to show a "
            "realistic price band instead of a single rigid number.*"
        )

with tab_eda:
    st.subheader("Data Cleaning Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial Rows", report["initial_rows"])
    c2.metric("Duplicates Removed", report["duplicates_removed"])
    c3.metric("Missing Values Filled", report["missing_before"])
    c4.metric("Final Clean Rows", report["final_rows"])

    st.subheader("3 Exploratory Charts")
    chart_paths = generate_eda_charts(df)
    for path in chart_paths:
        st.image(path, use_container_width=True)

with tab_metrics:
    st.subheader("Model Error Comparison (INR)")
    comp_df = pd.DataFrame(
        {
            "Model": ["Linear Regression", "Random Forest"],
            "MAE (₹)": [
                format_inr(results["lr_metrics"]["MAE"]),
                format_inr(results["rf_metrics"]["MAE"]),
            ],
            "RMSE (₹)": [
                format_inr(results["lr_metrics"]["RMSE"]),
                format_inr(results["rf_metrics"]["RMSE"]),
            ],
            "R² Score": [
                f"{results['lr_metrics']['R2']:.3f}",
                f"{results['rf_metrics']['R2']:.3f}",
            ],
        }
    )
    st.table(comp_df)

    st.subheader("Top 3 Most Influential Features (Permutation Importance)")
    st.dataframe(results["top_features"], use_container_width=True)
    st.bar_chart(results["top_features"].set_index("Feature")["Importance"])
