# 📊 Customer Churn Prediction using Machine Learning

## 📌 Project Overview

This project predicts whether a customer is likely to churn based on demographic and subscription-related information. Multiple machine learning models were trained and evaluated, and the best-performing model was deployed as an interactive Streamlit web application.

---

## 🎯 Problem Statement

Customer churn is a major challenge for subscription-based businesses. Predicting customers who are likely to leave enables businesses to take proactive retention measures and reduce customer attrition.

---

## 📂 Dataset

The dataset contains **1,000 customer records** with the following features:

- Age
- Gender
- Tenure
- Monthly Charges
- Total Charges

**Target Variable:**

- Churn (Yes / No)

---

## 🔍 Exploratory Data Analysis

The following analyses were performed:

- Target Distribution
- Gender Distribution
- Monthly Charges Distribution
- Tenure Distribution
- Correlation Matrix

---

## ⚙️ Data Preprocessing

- Removed unnecessary features
- Label Encoding
- Feature Scaling using StandardScaler
- Train-Test Split
- Addressed class imbalance using `class_weight='balanced'`

---

## 🤖 Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

Hyperparameter tuning was performed using **GridSearchCV**.

---

## 📈 Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score

The best-performing model was selected for deployment.

---

## 💻 Streamlit Application

The trained model was deployed using **Streamlit** to provide real-time churn predictions.

### Application Preview

![Streamlit App](images/app_screenshot.png)

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── notebook.ipynb
├── model.pkl
├── scaler.pkl
├── customer_churn_data.csv
├── requirements.txt
├── README.md
├── .gitignore
└── images/
    └── app_screenshot.png
```

---

## 📌 Future Improvements

- Deploy the application on Streamlit Community Cloud
- Improve handling of class imbalance using SMOTE
- Add feature importance and SHAP explanations
- Build a more interactive dashboard

---

## 👤 Author

**Gangamani M**