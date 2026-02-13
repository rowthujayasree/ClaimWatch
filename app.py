# ================================
# ClaimWatch AI - Insurance Fraud Detection
# Single File Streamlit Application
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import google.generativeai as genai

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(page_title="ClaimWatch AI", layout="wide")

st.title("🚨 ClaimWatch AI – Insurance Fraud Detection Platform")
st.markdown("AI-powered system to detect fraudulent insurance claims.")

# ------------------------------
# Sidebar - Google AI API Key
# ------------------------------
st.sidebar.header("🔑 Google AI Studio Configuration")

api_key = st.sidebar.text_input("Enter Google AI Studio API Key", type="password")

if api_key:
    genai.configure(api_key=api_key)
    model_ai = genai.GenerativeModel("gemini-1.5-flash")

# ------------------------------
# Upload Dataset
# ------------------------------
st.header("📂 Upload Insurance Dataset (.csv)")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ------------------------------
    # Data Preprocessing
    # ------------------------------
    st.header("🧹 Data Preprocessing")

    # Handle categorical variables
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = le.fit_transform(df[col])

    # Assuming target column name
    if "fraud_reported" in df.columns:
        target_col = "fraud_reported"
    else:
        target_col = df.columns[-1]  # last column as default

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ------------------------------
    # Train Test Split
    # ------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # ------------------------------
    # Model Training
    # ------------------------------
    st.header("🤖 Model Training - Random Forest")

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    st.success(f"✅ Model Accuracy: {accuracy:.2f}")

    # ------------------------------
    # Performance Metrics
    # ------------------------------
    st.subheader("📊 Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("📌 Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    st.pyplot(fig)

    # ------------------------------
    # Manual Prediction Section
    # ------------------------------
    st.header("🔎 Predict New Insurance Claim")

    input_data = []

    for col in X.columns:
        value = st.number_input(f"Enter {col}", value=0.0)
        input_data.append(value)

    if st.button("Predict Fraud Risk"):

        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        if prediction == 1:
            st.error(f"🚨 Fraudulent Claim Detected!")
        else:
            st.success("✅ Legitimate Claim")

        st.info(f"Risk Score (Fraud Probability): {probability:.2f}")

        # ------------------------------
        # Google AI Explanation
        # ------------------------------
        if api_key:
            st.subheader("🧠 AI Investigation Explanation")

            prompt = f"""
            The insurance claim fraud model predicted:
            Prediction: {prediction}
            Fraud Probability: {probability}

            Explain why this claim might be risky and suggest investigation steps.
            """

            response = model_ai.generate_content(prompt)
            st.write(response.text)

else:
    st.info("👆 Please upload the insurance dataset to begin.")