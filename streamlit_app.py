import streamlit as st
import requests

st.title("Customer Churn Predictor")

credit_score = st.slider("Credit Score", 300, 900, 600)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 100, 30)
tenure = st.slider("Tenure", 0, 10, 3)
balance = st.number_input("Balance", value=1000.0)
num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
has_cr_card = st.selectbox("Has Credit Card", [1, 0])
is_active = st.selectbox("Is Active Member", [1, 0])
salary = st.number_input("Estimated Salary", value=50000.0)

if st.button("Predict"):                    # ← request must be inside here
    response = requests.post("http://127.0.0.1:8000/predict", json={
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary
    })
    result = response.json()
    st.metric("Churn Probability", f"{result['churn_probability']:.1%}")
    if result['prediction'] == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer likely to stay")