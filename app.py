import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
# Professional Dark Chart Theme
px.defaults.template = "plotly_dark"
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# Load Customer Dataset
DATA_PATH = BASE_DIR / "customer_data.csv.csv"

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# KPI Calculations
total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
active_customers = (df["Churn"] == "No").sum()

churn_rate = (churned_customers / total_customers) * 100
average_monthly_charges = df["MonthlyCharges"].mean()
average_tenure = df["tenure"].mean()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "churn_model.pkl", "rb") as file:
    model = pickle.load(file)

with open(BASE_DIR / "scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# ---------------- CUSTOM CSS ----------------

# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Churn Analytics")

st.sidebar.caption("AI-Powered Customer Analytics Platform")

st.sidebar.divider()

st.sidebar.subheader("📁 Project Information")

st.sidebar.write("**Dataset:** Telco Customer Churn")

st.sidebar.write("**Total Records:** 7,043")

st.sidebar.write("**Algorithm:** Logistic Regression")

st.sidebar.write("**Model Accuracy:** 73.88%")

st.sidebar.divider()

st.sidebar.subheader("🛠️ Technologies")

st.sidebar.write("🐍 Python")
st.sidebar.write("📊 Pandas")
st.sidebar.write("📈 Plotly")
st.sidebar.write("🤖 Scikit-learn")
st.sidebar.write("🎨 Streamlit")

st.sidebar.divider()

st.sidebar.success("Model Status: Active")

st.sidebar.caption("Customer Churn Prediction Project")
st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111a2e;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #a78bfa;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
}

.metric-card {
    background: linear-gradient(135deg, #192641, #30245c);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #493b80;
    text-align: center;
}

.metric-title {
    color: #cbd5e1;
    font-size: 14px;
}

.metric-value {
    color: #c4b5fd;
    font-size: 27px;
    font-weight: bold;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #9333ea);
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #6d28d9;
    color: white;
}

h2, h3 {
    color: #c4b5fd;
}
            /* Improve Metric Visibility */

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #c4b5fd !important;
}

[data-testid="stMetricDelta"] {
    color: #a78bfa !important;
}

            /* Sidebar Text Visibility */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #c4b5fd !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] .stMarkdown {
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #64748b !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">📊 Customer Churn Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Customer Retention & Churn Prediction Platform</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# ---------------- TOP METRIC CARDS ----------------

# ---------------- CUSTOMER OVERVIEW KPI CARDS ----------------

st.subheader("📌 Customer Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", f"{total_customers:,}")

with col2:
    st.metric("Churned Customers", f"{churned_customers:,}")

with col3:
    st.metric("Active Customers", f"{active_customers:,}")

with col4:
    st.metric("Churn Rate", f"{churn_rate:.2f}%")

st.write("")
st.divider()

# ---------------- CUSTOMER CHURN ANALYSIS ----------------

st.header("📊 Customer Churn Analysis")

# Create Two Columns
col1, col2 = st.columns(2)

# Chart 1: Churn Distribution
with col1:
    st.subheader("1. Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts().reset_index()
    churn_counts.columns = ["Churn", "Customers"]

    fig1 = px.pie(
        churn_counts,
        names="Churn",
        values="Customers",
        hole=0.5,
        title="Churn vs Non-Churn Customers",
        color="Churn",
        color_discrete_map={"Yes": "#ef4444", "No": "#8b5cf6"}
    )

    st.plotly_chart(fig1, use_container_width=True)


# Chart 2: Churn by Contract
with col2:
    st.subheader("2. Churn by Contract Type")

    fig2 = px.histogram(
        df,
        x="Contract",
        color="Churn",
        barmode="group",
        title="Customer Churn by Contract",
        color_discrete_map={"Yes": "#ef4444", "No": "#8b5cf6"}
    )

    st.plotly_chart(fig2, use_container_width=True)


st.divider()

# Second Row
col3, col4 = st.columns(2)

# Chart 3: Payment Method
with col3:
    st.subheader("3. Churn by Payment Method")

    fig3 = px.histogram(
        df,
        x="PaymentMethod",
        color="Churn",
        barmode="group",
        title="Churn by Payment Method",
        color_discrete_map={"Yes": "#ef4444", "No": "#8b5cf6"}
    )

    st.plotly_chart(fig3, use_container_width=True)


# Chart 4: Tenure Analysis
with col4:
    st.subheader("4. Customer Tenure Analysis")

    fig4 = px.box(
        df,
        x="Churn",
        y="tenure",
        color="Churn",
        title="Customer Tenure vs Churn",
        color_discrete_map={"Yes": "#ef4444", "No": "#8b5cf6"}
    )

    st.plotly_chart(fig4, use_container_width=True)


st.divider()

# ---------------- REVENUE ANALYSIS ----------------


st.header("💰 Revenue Analysis")

# Revenue KPI Calculations
total_revenue = df["TotalCharges"].sum()
avg_monthly_revenue = df["MonthlyCharges"].mean()
total_customers = df.shape[0]

rev1, rev2, rev3 = st.columns(3)

with rev1:
    st.metric("💰 Total Revenue", f"${total_revenue:,.2f}")

with rev2:
    st.metric("📊 Average Monthly Charges", f"${avg_monthly_revenue:,.2f}")

with rev3:
    st.metric("👥 Total Customers", f"{total_customers:,}")


st.divider()

# 1. Monthly Charges by Customer Status
st.subheader("1. Monthly Charges by Customer Status")

fig5 = px.box(
    df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges: Churn vs Non-Churn",
    color_discrete_map={
        "Yes": "#ef4444",
        "No": "#8b5cf6"
    },
    template="plotly_dark"
)

st.plotly_chart(fig5, use_container_width=True)


# 2. Revenue by Contract Type
st.subheader("2. Revenue by Contract Type")

revenue_contract = (
    df.groupby("Contract")["TotalCharges"]
    .sum()
    .reset_index()
)

fig6 = px.bar(
    revenue_contract,
    x="Contract",
    y="TotalCharges",
    color="Contract",
    text_auto=".2s",
    title="Total Revenue by Contract Type",
    template="plotly_dark"
)

st.plotly_chart(fig6, use_container_width=True)


# 3. Average Monthly Charges by Contract
st.subheader("3. Average Monthly Charges by Contract")

avg_contract = (
    df.groupby("Contract")["MonthlyCharges"]
    .mean()
    .reset_index()
)

fig7 = px.bar(
    avg_contract,
    x="Contract",
    y="MonthlyCharges",
    color="Contract",
    text_auto=".2f",
    title="Average Monthly Charges by Contract",
    template="plotly_dark"
)

st.plotly_chart(fig7, use_container_width=True)


# 4. Revenue by Churn Status
st.subheader("4. Revenue by Customer Churn Status")

churn_revenue = (
    df.groupby("Churn")["TotalCharges"]
    .sum()
    .reset_index()
)

fig8 = px.pie(
    churn_revenue,
    names="Churn",
    values="TotalCharges",
    hole=0.5,
    title="Revenue Contribution by Churn Status",
    color="Churn",
    color_discrete_map={
        "Yes": "#ef4444",
        "No": "#8b5cf6"
    }
)

st.plotly_chart(fig8, use_container_width=True)

st.divider()

# ---------------- BUSINESS INSIGHTS ----------------


st.header("💡 Business Insights")

churned_df = df[df["Churn"] == "Yes"]
total_churned = len(churned_df)
total_customers = len(df)

# Churn Rate
churn_rate = (total_churned / total_customers) * 100 if total_customers > 0 else 0

# Insight 1: Highest Churn Contract
contract_churn = churned_df["Contract"].value_counts()
highest_contract = contract_churn.idxmax() if not contract_churn.empty else "N/A"

# Insight 2: Highest Churn Payment Method
payment_churn = churned_df["PaymentMethod"].value_counts()
highest_payment = payment_churn.idxmax() if not payment_churn.empty else "N/A"

# Insight 3: Average Tenure
avg_churn_tenure = churned_df["tenure"].mean()

# Insight 4: Average Monthly Charges
avg_churn_charges = churned_df["MonthlyCharges"].mean()

# KPI Cards
col1, col2 = st.columns(2)

with col1:
    st.metric("📉 Customer Churn Rate", f"{churn_rate:.2f}%")

with col2:
    st.metric("🚨 Churned Customers", f"{total_churned:,}")


st.subheader("📌 Key Business Findings")

insight1, insight2 = st.columns(2)

with insight1:
    st.info(f"""
    **📄 Highest Churn Contract**

    {highest_contract}

    This contract has the highest number of churned customers.
    """)

with insight2:
    st.info(f"""
    **💳 Highest Churn Payment Method**

    {highest_payment}

    This payment method has the highest number of churned customers.
    """)

insight3, insight4 = st.columns(2)

with insight3:
    st.success(f"""
    **📅 Average Customer Tenure**

    {avg_churn_tenure:.1f} Months
    """)

with insight4:
    st.warning(f"""
    **💰 Average Monthly Charges**

    ${avg_churn_charges:.2f}
    """)


# Business Recommendations
st.subheader("🎯 Business Recommendations")

st.markdown("""
- Offer special discounts to customers with a high risk of leaving.
- Encourage customers to choose long-term contracts.
- Provide better support to month-to-month customers.
- Analyze payment-related issues and improve payment options.
- Introduce loyalty rewards to improve customer retention.
""")

st.divider()


# ---------------- INTERACTIVE DATA FILTERS ----------------


st.header("🔎 Explore Customer Data")

# Customer Filters
st.subheader("🎯 Filter Customers")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    selected_contract = st.selectbox(
        "Select Contract",
        ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    )

with filter_col2:
    selected_churn = st.selectbox(
        "Select Churn Status",
        ["All", "Yes", "No"]
    )

with filter_col3:
    selected_payment = st.selectbox(
        "Select Payment Method",
        ["All"] + sorted(df["PaymentMethod"].dropna().unique().tolist())
    )


# Apply Filters
filtered_df = df.copy()

if selected_contract != "All":
    filtered_df = filtered_df[
        filtered_df["Contract"] == selected_contract
    ]

if selected_churn != "All":
    filtered_df = filtered_df[
        filtered_df["Churn"] == selected_churn
    ]

if selected_payment != "All":
    filtered_df = filtered_df[
        filtered_df["PaymentMethod"] == selected_payment
    ]


st.divider()

# Customer Summary
st.subheader("📊 Customer Summary")

filter_metric1, filter_metric2, filter_metric3 = st.columns(3)

with filter_metric1:
    st.metric("👥 Total Customers", f"{len(filtered_df):,}")

with filter_metric2:
    avg_charges = filtered_df["MonthlyCharges"].mean()

    st.metric(
        "💰 Average Monthly Charges",
        f"${avg_charges:,.2f}" if not filtered_df.empty else "$0.00"
    )

with filter_metric3:
    total_revenue = filtered_df["TotalCharges"].sum()

    st.metric(
        "📈 Total Revenue",
        f"${total_revenue:,.2f}"
    )


st.divider()

# Customer Data Preview
st.subheader("📋 Customer Data Preview")

st.caption(f"Showing {len(filtered_df)} customer records")

st.dataframe(
    filtered_df,
    use_container_width=True,
    height=400
)


# Download CSV
st.subheader("📥 Download Filtered Data")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Data (CSV)",
    data=csv_data,
    file_name="filtered_customer_data.csv",
    mime="text/csv"
)

st.divider()


# ---------------- CUSTOMER INPUT FORM ----------------

st.subheader("👤 Customer Information")

st.write("Enter customer details to predict the possibility of churn.")

with st.form("customer_form"):

    st.markdown("### Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])

    with c2:
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])

    with c3:
        partner = st.selectbox("Partner", ["No", "Yes"])

    c4, c5 = st.columns(2)

    with c4:
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    with c5:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    st.markdown("### Services Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        phone = st.selectbox("Phone Service", ["Yes", "No"])

    with c2:
        if phone == "No":
            multiple = "No phone service"
            st.selectbox("Multiple Lines", ["No phone service"], disabled=True)
        else:
            multiple = st.selectbox("Multiple Lines", ["No", "Yes"])

    with c3:
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )

    with c2:
        backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"]
        )

    with c3:
        protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"]
        )

    with c2:
        tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )

    with c3:
        movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"]
        )

    st.markdown("### Contract & Billing Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with c2:
        paperless = st.selectbox(
            "Paperless Billing",
            ["No", "Yes"]
        )

    with c3:
        payment = st.selectbox(
            "Payment Method",
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ]
        )

    c1, c2 = st.columns(2)

    with c1:
        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

    with c2:
        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    st.write("")

    predict = st.form_submit_button(
        "🔮 Predict Customer Churn",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------

if predict:

    input_data = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,

        "gender_Male": 1 if gender == "Male" else 0,
        "Partner_Yes": 1 if partner == "Yes" else 0,
        "Dependents_Yes": 1 if dependents == "Yes" else 0,
        "PhoneService_Yes": 1 if phone == "Yes" else 0,

        "MultipleLines_No phone service": 1 if multiple == "No phone service" else 0,
        "MultipleLines_Yes": 1 if multiple == "Yes" else 0,

        "InternetService_Fiber optic": 1 if internet == "Fiber optic" else 0,
        "InternetService_No": 1 if internet == "No" else 0,

        "OnlineSecurity_No internet service": 1 if security == "No internet service" else 0,
        "OnlineSecurity_Yes": 1 if security == "Yes" else 0,

        "OnlineBackup_No internet service": 1 if backup == "No internet service" else 0,
        "OnlineBackup_Yes": 1 if backup == "Yes" else 0,

        "DeviceProtection_No internet service": 1 if protection == "No internet service" else 0,
        "DeviceProtection_Yes": 1 if protection == "Yes" else 0,

        "TechSupport_No internet service": 1 if support == "No internet service" else 0,
        "TechSupport_Yes": 1 if support == "Yes" else 0,

        "StreamingTV_No internet service": 1 if tv == "No internet service" else 0,
        "StreamingTV_Yes": 1 if tv == "Yes" else 0,

        "StreamingMovies_No internet service": 1 if movies == "No internet service" else 0,
        "StreamingMovies_Yes": 1 if movies == "Yes" else 0,

        "Contract_One year": 1 if contract == "One year" else 0,
        "Contract_Two year": 1 if contract == "Two year" else 0,

        "PaperlessBilling_Yes": 1 if paperless == "Yes" else 0,

        "PaymentMethod_Credit card (automatic)": 1 if payment == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if payment == "Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if payment == "Mailed check" else 0
    }

    input_df = pd.DataFrame([input_data])

    # Feature Alignment
    input_df = input_df[scaler.feature_names_in_]

    # Scaling
    scaled_data = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    # Risk Level
    if probability >= 0.60:
        risk_level = "High Risk"
        risk_color = "🔴"
    elif probability >= 0.30:
        risk_level = "Medium Risk"
        risk_color = "🟡"
    else:
        risk_level = "Low Risk"
        risk_color = "🟢"

    st.divider()

    st.header("📈 Customer Churn Prediction Results")

    # Prediction Metrics
    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    with result_col2:
        st.metric(
            "Customer Status",
            "Churn" if prediction == 1 else "Stay"
        )

    with result_col3:
        st.metric(
            "Risk Level",
            risk_level
        )

    # Probability Progress
    st.subheader("📊 Churn Probability Analysis")

    st.progress(float(probability))

    st.caption(
        f"Estimated Churn Probability: {probability * 100:.2f}%"
    )

    # Customer Result
    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")
        st.write("This customer has been classified as likely to leave the service.")
    else:
        st.success("✅ Customer is likely to Stay")
        st.write("This customer has been classified as likely to continue the service.")

    # Risk Analysis
    st.subheader("🚦 Customer Risk Analysis")

    st.warning(f"{risk_color} Customer Risk Level: {risk_level}")

    # Business Recommendations
    st.subheader("💡 Business Recommendations")

    if probability >= 0.60:
        st.error("""
        - Contact the customer immediately.
        - Offer special retention discounts.
        - Provide personalized customer support.
        - Understand the reason for dissatisfaction.
        """)

    elif probability >= 0.30:
        st.warning("""
        - Monitor customer activity.
        - Offer loyalty benefits.
        - Improve customer engagement.
        - Provide attractive service packages.
        """)

    else:
        st.success("""
        - Maintain good customer relationships.
        - Provide regular service updates.
        - Offer loyalty rewards.
        - Continue monitoring customer satisfaction.
        """)

    st.info(
        "This prediction is generated using a trained Machine Learning model. "
        "The probability and risk level are estimates, not guarantees."
    )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>Developed with Python | Machine Learning | Streamlit</center>",
    unsafe_allow_html=True
)