import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import r2_score, mean_squared_error

# Load the trained model
model = joblib.load("model/abr.pkl")
# Load the dataset

st.title("House Price Prediction using AdaBoost Regressor")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:")
    st.dataframe(df.head())

    # Prepare the data
    st.subheader("select the target column")
    target_column = st.selectbox("Select the target column", df.columns)
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Make predictions
    y_pred = model.predict(X)
    # Display results
    st.subheader("Predictions")
    results = pd.DataFrame({"Actual": y, "Predicted": y_pred})
    st.dataframe(results)

    # Calculate and display metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    st.subheader("Model Performance")
    st.write(f"Root Mean Squared Error: {rmse}")
    st.write(f"R^2 Score: {r2}")

    # corelation heatmap
    st.subheader("Correlation Heatmap")
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", linewidths=0.5)
    st.pyplot(plt)

    # scatter plot
    st.subheader("Actual vs Predicted Scatter Plot")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y, y=y_pred)
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted Scatter Plot")
    st.pyplot(plt)

    # residual plot
    st.subheader("Residual Plot")
    residuals = y - y_pred
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_pred, y=residuals)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    st.pyplot(plt)
