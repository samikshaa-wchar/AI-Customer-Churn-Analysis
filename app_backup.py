import streamlit as st
import pandas as pd
import pickle

# Load Model and Scaler
with open("churn_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the company.")

st.divider()

# Customer Details
st.header("Enter Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (Months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )
    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )
    security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )
    backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col2:
    device = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )
    tech = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )
    tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )
    movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 840.0)

st.divider()

# Prediction Button
if st.button("Predict Customer Churn", use_container_width=True):

    input_data = {
        "SeniorCitizen": senior,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,

        "gender_Male": int(gender == "Male"),
        "Partner_Yes": int(partner == "Yes"),
        "Dependents_Yes": int(dependents == "Yes"),
        "PhoneService_Yes": int(phone == "Yes"),

        "MultipleLines_No phone service": int(multiple == "No phone service"),
        "MultipleLines_Yes": int(multiple == "Yes"),

        "InternetService_Fiber optic": int(internet == "Fiber optic"),
        "InternetService_No": int(internet == "No"),

        "OnlineSecurity_No internet service": int(security == "No internet service"),
        "OnlineSecurity_Yes": int(security == "Yes"),

        "OnlineBackup_No internet service": int(backup == "No internet service"),
        "OnlineBackup_Yes": int(backup == "Yes"),

        "DeviceProtection_No internet service": int(device == "No internet service"),
        "DeviceProtection_Yes": int(device == "Yes"),

        "TechSupport_No internet service": int(tech == "No internet service"),
        "TechSupport_Yes": int(tech == "Yes"),

        "StreamingTV_No internet service": int(tv == "No internet service"),
        "StreamingTV_Yes": int(tv == "Yes"),

        "StreamingMovies_No internet service": int(movies == "No internet service"),
        "StreamingMovies_Yes": int(movies == "Yes"),

        "Contract_One year": int(contract == "One year"),
        "Contract_Two year": int(contract == "Two year"),

        "PaperlessBilling_Yes": int(paperless == "Yes"),

        "PaymentMethod_Credit card (automatic)": int(payment == "Credit card (automatic)"),
        "PaymentMethod_Electronic check": int(payment == "Electronic check"),
        "PaymentMethod_Mailed check": int(payment == "Mailed check")
    }

    # Arrange features in correct order
    input_df = pd.DataFrame([input_data])

    input_df = input_df[scaler.feature_names_in_]

    # Scale Input
    scaled_data = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn!")
    else:
        st.success("✅ Customer is likely to Stay!")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "Prediction is generated using the trained Logistic Regression model."
    )