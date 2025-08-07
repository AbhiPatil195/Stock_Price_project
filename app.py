import streamlit as st
import pandas as pd
import numpy as np
import joblib
from src.data_preprocessing import load_and_clean_data

# Load the trained model
model = joblib.load('models/best_model.pkl')

# Set page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# Title and description
st.title("Loan Approval Prediction System")

# Sidebar inputs
st.sidebar.header("Customer Information")

# Input fields
with st.sidebar:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    
    applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
    loan_amount = st.number_input("Loan Amount", min_value=0, value=100)
    loan_term = st.number_input("Loan Term (months)", min_value=0, value=360)
    credit_history = st.selectbox("Credit History", ["Good", "Bad"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Convert inputs to model features
def preprocess_inputs():
    # Create dataframe
    input_data = pd.DataFrame({
        'Gender': [1 if gender == "Male" else 0],
        'Married': [1 if married == "Yes" else 0],
        'Dependents': [dependents],
        'Education': [1 if education == "Graduate" else 0],
        'Self_Employed': [1 if self_employed == "Yes" else 0],
        'ApplicantIncome': [applicant_income],
        'CoapplicantIncome': [coapplicant_income],
        'LoanAmount': [loan_amount],
        'Loan_Amount_Term': [loan_term],
        'Credit_History': [1 if credit_history == "Good" else 0],
        'Property_Area': [2 if property_area == "Urban" else 1 if property_area == "Semiurban" else 0]
    })
    
    # Add derived features
    input_data['Total_Income'] = input_data['ApplicantIncome'] + input_data['CoapplicantIncome']
    input_data['Income_per_Loan'] = input_data['Total_Income'] / input_data['LoanAmount']
    
    return input_data

# Main content
st.markdown("""
This application predicts the likelihood of loan approval based on customer information. 
Please fill in the details on the left sidebar and click "Predict" to get the result.
""")

# Prediction button
if st.button("Predict"):
    # Get input data
    input_data = preprocess_inputs()
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    # Display results
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.success("Loan Approved! 🎉")
    else:
        st.error("Loan Not Approved 😔")
    
    # Show probability
    st.write(f"Confidence: {max(probability)*100:.2f}%")
    
    # Display key factors
    st.subheader("Key Factors")
    st.write("The following factors were considered:")
    st.write(
        f"- Total Income: ${input_data['Total_Income'].values[0]:,.2f}"
    )
    st.write(
        f"- Income per Loan: ${input_data['Income_per_Loan'].values[0]:,.2f}"
    )
    st.write(f"- Property Area: {property_area}")
    st.write(f"- Credit History: {credit_history}")
