import streamlit as st
import pandas as pd
import joblib

# -------------------------
# Load trained model
# -------------------------
model = joblib.load("best_churn_pipeline.pkl")

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")

st.title("📊 Customer Churn Prediction")
st.write("Enter customer details and click Predict.")

# -------------------------
# User Inputs
# -------------------------

credit_score = st.number_input("Credit Score", 300, 900, 650)

country = st.selectbox(
    "Country",
    ["France", "Germany", "Spain"]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.number_input("Age", 18, 100, 35)

tenure = st.number_input("Tenure", 0, 10, 5)

balance = st.number_input("Balance", 0.0, 300000.0, 60000.0)

num_products = st.number_input("Number of Products", 1, 4, 2)

has_card = st.selectbox(
    "Has Credit Card",
    [0,1]
)

active_member = st.selectbox(
    "Active Member",
    [0,1]
)

salary = st.number_input(
    "Estimated Salary",
    0.0,
    300000.0,
    50000.0
)

# -------------------------
# Feature Engineering
# -------------------------

balance_per_product = balance / num_products

salary_balance_ratio = salary / (balance + 1)

if age < 35:
    age_group = "18-34"
elif age < 45:
    age_group = "35-44"
elif age < 55:
    age_group = "45-54"
else:
    age_group = "55+"

if tenure <= 2:
    tenure_bucket = "0-2"
elif tenure <= 5:
    tenure_bucket = "3-5"
elif tenure <= 10:
    tenure_bucket = "6-10"
else:
    tenure_bucket = "10+"

high_balance = 1 if balance > 50000 else 0

# -------------------------
# Prediction
# -------------------------

if st.button("Predict Churn"):

    sample = pd.DataFrame({

    "CreditScore": [credit_score],
    "Geography": [country],
    "Gender": [gender],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_products],
    "HasCrCard": [has_card],
    "IsActiveMember": [active_member],
    "EstimatedSalary": [salary],

    "balance_per_product": [balance_per_product],
    "salary_balance_ratio": [salary_balance_ratio],
    "age_group": [age_group],
    "tenure_bucket": [tenure_bucket],
    "high_balance": [high_balance]

})

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn.")
    else:
        st.success("✅ Customer is NOT likely to Churn.")

    st.write(f"### Churn Probability : {probability:.2%}")