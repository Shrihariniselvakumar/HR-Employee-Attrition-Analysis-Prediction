import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Load assets
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

df = pd.read_csv("C:/Users/shrih/OneDrive/Desktop/Hr analysis attrition Project/HR_analysis_no_outliers.csv")
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

# Clean columns
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

# Convert attrition
df["attrition"] = df["attrition"].map({"Yes": 1, "No": 0})

# Metrics
total_emp = len(df)
attrition_rate = df["attrition"].mean() * 100
avg_salary = df["monthly_income"].mean()
avg_years = df["years_at_company"].mean()
st.set_page_config(page_title="HR Attrition Dashboard", layout="wide")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Dashboard",
    "Data Exploration",
    "Prediction",
    "Feature Importance"
])

# ---------------- DASHBOARD ----------------
# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.title("📊 HR Attrition Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", total_emp)
    col2.metric("Attrition Rate (%)", f"{attrition_rate:.2f}")
    col3.metric("Avg Salary", f"{avg_salary:.0f}")
    col4.metric("Avg Tenure", f"{avg_years:.1f} yrs")

    st.subheader("Attrition Distribution")
    fig, ax = plt.subplots()
    df["attrition"].value_counts().plot(kind='bar', ax=ax)
    st.pyplot(fig)

# ---------------- DATA EXPLORATION ----------------
elif page == "Data Exploration":
    st.title("🔍 Data Exploration")

    st.write(df.head())

    column = st.selectbox("Select column", df.columns)

    fig, ax = plt.subplots()
    sns.histplot(df[column], kde=True, ax=ax)
    st.pyplot(fig)

# ---------------- PREDICTION ----------------
elif page == "Prediction":
    st.title("🤖 Attrition Prediction")

    st.subheader("Enter Employee Details")

    age = st.slider("Age", 18, 60, 30)
    monthly_income = st.number_input("Monthly Income", 1000, 50000, 10000)
    years = st.slider("Years at Company", 0, 40, 5)
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    overtime = st.selectbox("Overtime", ["Yes", "No"])

    overtime = 1 if overtime == "Yes" else 0

    input_data = np.array([[age, monthly_income, years, job_satisfaction, overtime]])

    input_scaled = scaler.transform(input_data)

    if st.button("Predict"):
        prediction = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        if prediction == 1:
            st.error(f"⚠️ High Attrition Risk: {prob*100:.2f}%")
        else:
            st.success(f"✅ Low Attrition Risk: {prob*100:.2f}%")

# ---------------- FEATURE IMPORTANCE ----------------
elif page == "Feature Importance":
    st.title("📈 Feature Importance")

    features = ["age", "monthly_income", "years_at_company", "job_satisfaction", "over_time"]
    importances = model.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots()
    sns.barplot(x="Importance", y="Feature", data=imp_df, ax=ax)
    st.pyplot(fig)