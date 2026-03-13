import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="Wine Prediction System")
st.title("🍷 Multi-Model Prediction System")

# Sidebar for Model Selection
st.sidebar.header("Settings")
algo = st.sidebar.selectbox("Select Algorithm", 
    ["Linear Regression", "Multiple Regression", "Polynomial Regression", "Logistic Regression", "KNN"])

# Input Fields (Simplified for demo, you can add more)
alcohol = st.number_input("Alcohol Content", value=10.0)
volatile_acidity = st.number_input("Volatile Acidity", value=0.5)
sulphates = st.number_input("Sulphates", value=0.6)

# Load shared scaler and metrics
scaler = joblib.load('models/scaler.pkl')
metrics = joblib.load('models/metrics.pkl') # Load the metrics

# Display accuracy in the sidebar or main page
score_type = "R² Score" if algo in ["Linear Regression", "Multiple Regression", "Polynomial Regression"] else "Accuracy"
st.sidebar.metric(label=f"Model {score_type}", value=f"{metrics[algo]:.2%}")

if st.button("Predict"):
    if algo == "Linear Regression":
        model = joblib.load('models/linear_reg.pkl')
        res = model.predict([[alcohol]])
        st.success(f"Predicted Quality Score: {res[0]:.2f}")

    elif algo == "Multiple Regression":
        model = joblib.load('models/multiple_reg.pkl')
        # Note: MLR needs ALL features. For simplicity, we'll use means for missing ones
        # In a real app, you'd create inputs for all 11 columns
        dummy_data = np.zeros((1, 11)) 
        dummy_data[0, 10] = alcohol # index of alcohol
        res = model.predict(dummy_data)
        st.success(f"Predicted Quality Score: {res[0]:.2f}")

    elif algo in ["Logistic Regression", "KNN"]:
        path = 'models/logistic_clf.pkl' if algo == "Logistic Regression" else 'models/knn_clf.pkl'
        model = joblib.load(path)
        # Scale the inputs
        dummy_data = np.zeros((1, 11))
        dummy_data[0, 10] = alcohol
        scaled_input = scaler.transform(dummy_data)
        res = model.predict(scaled_input)
        label = "High Quality (7+)" if res[0] == 1 else "Standard Quality (<7)"
        st.info(f"Classification Result: {label}")