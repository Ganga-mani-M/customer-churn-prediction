# Gender - > 1 is Female 0 is Male 
# Churn - >  1 is Yes 0 is NO
# scaler is exported as scaler.pkl

import streamlit as st 
import joblib 
import numpy as np 
from pathlib import Path

# BASE_DIR = Path(__file__).parent

BASE_DIR = Path(__file__).resolve().parent
print("BASE_DIR:", BASE_DIR)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# st.title("Churn prediction app")

st.title("📊 Customer Churn Prediction")
st.markdown("""
Predict whether a customer is likely to **churn** based on their profile.

Please enter the customer details below.
""")

# st.divider()

st.divider()
st.write("Please enter the values and hit the predict button for getting the prediction.")

st.divider()


col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=10, max_value=100, value=30)
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=130, value=10)

with col2:
    monthly_charge = st.number_input("Monthly Charge ($)", min_value=30.0, max_value=150.0, value=75.0)
    gender = st.selectbox("Gender", ["Male", "Female"])

st.divider()



scaler = joblib.load(BASE_DIR / "scaler.pkl")
model = joblib.load(BASE_DIR / "model.pkl")



PredictButton = st.button("🔍 Predict Churn", use_container_width=True)


if PredictButton:
    selected_gender = 1 if gender == "Female" else 0

    x = np.array([[age, selected_gender, tenure, monthly_charge]])
    x_array = scaler.transform(x)

    prediction = model.predict(x_array)[0]

    if prediction == 1:
        st.error("⚠️ Prediction: Customer is likely to Churn.")
    else:
        st.success("✅ Prediction: Customer is likely to Stay.")




st.sidebar.title("About")

st.sidebar.info("""
**Customer Churn Prediction App**

**Model:** Support Vector Machine

**Features Used**
- Age
- Gender
- Tenure
- Monthly Charge
""")


st.divider()
st.caption("Developed using Streamlit and Scikit-learn")




