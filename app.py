from pathlib import Path
import pickle

import pandas as pd
import numpy as np

import streamlit as st

import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="ANN Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"

# ==================================================
# LOAD CSS
# ==================================================

with open(BASE_DIR / "style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ==================================================
# LOAD DATASET
# ==================================================

df = pd.read_csv(DATA_PATH)

# ==================================================
# LOAD MODEL FILES
# ==================================================

model = load_model(
    MODELS_DIR / "ann_model.keras"
)

scaler = pickle.load(
    open(MODELS_DIR / "scaler.pkl", "rb")
)

geo_encoder = pickle.load(
    open(MODELS_DIR / "geography_encoder.pkl", "rb")
)

gender_encoder = pickle.load(
    open(MODELS_DIR / "gender_encoder.pkl", "rb")
)

# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="main-header">
        <h1>📊 Customer Churn Prediction Dashboard</h1>
        <p>Artificial Neural Network Based Prediction System</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==================================================
# OVERVIEW
# ==================================================

st.markdown("## 📋 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Rows",
        df.shape[0]
    )

with col2:
    st.metric(
        "Columns",
        df.shape[1]
    )

with col3:
    st.metric(
        "Churn Customers",
        int(df["Exited"].sum())
    )

with col4:
    st.metric(
        "Retention Rate",
        f"{(1-df['Exited'].mean())*100:.2f}%"
    )

# ==================================================
# DATA PREVIEW
# ==================================================

st.markdown("## 🔍 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# ==================================================
# VISUALIZATIONS
# ==================================================

st.markdown("## 📈 Exploratory Data Analysis")

col1, col2 = st.columns(2)

# -------------------------
# Churn Distribution
# -------------------------

with col1:

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="Exited",
        hue="Exited",
        palette="viridis",
        legend=False,
        ax=ax
    )

    ax.set_title(
        "Customer Churn Distribution"
    )

    st.pyplot(fig)

# -------------------------
# Geography Distribution
# -------------------------

with col2:

    fig, ax = plt.subplots(figsize=(6,4))

    df["Geography"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    ax.set_title(
        "Customer Geography Distribution"
    )

    st.pyplot(fig)

# ==================================================
# HEATMAP
# ==================================================

st.markdown("## 🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(
    include=np.number
)

fig, ax = plt.subplots(
    figsize=(12,6)
)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)

# ==================================================
# PREDICTION SECTION
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div class="prediction-card">
        <h2>🔮 Customer Churn Prediction</h2>
    </div>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

# ==================================================
# INPUTS
# ==================================================

with col1:

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=650
    )

    geography = st.selectbox(
        "Geography",
        geo_encoder.classes_
    )

    gender = st.selectbox(
        "Gender",
        gender_encoder.classes_
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    tenure = st.number_input(
        "Tenure",
        min_value=0,
        max_value=10,
        value=5
    )

with col2:

    balance = st.number_input(
        "Balance",
        value=50000.0
    )

    num_products = st.number_input(
        "Number Of Products",
        min_value=1,
        max_value=4,
        value=2
    )

    has_cr_card = st.selectbox(
        "Has Credit Card",
        [0, 1]
    )

    is_active_member = st.selectbox(
        "Is Active Member",
        [0, 1]
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        value=50000.0
    )

# ==================================================
# PREDICT BUTTON
# ==================================================

if st.button("🚀 Predict Churn"):

    geography_encoded = geo_encoder.transform(
        [geography]
    )[0]

    gender_encoded = gender_encoder.transform(
        [gender]
    )[0]

    input_df = pd.DataFrame(
        [[
            credit_score,
            geography_encoded,
            gender_encoded,
            age,
            tenure,
            balance,
            num_products,
            has_cr_card,
            is_active_member,
            estimated_salary
        ]],
        columns=[
            "CreditScore",
            "Geography",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary"
        ]
    )

    input_scaled = scaler.transform(
        input_df
    )

    prediction = model.predict(
        input_scaled,
        verbose=0
    )

    probability = prediction[0][0]

    st.markdown("## 🎯 Prediction Result")

    if probability > 0.5:

        st.error(
            f"""
            Customer is likely to leave.

            Churn Probability: {probability:.2%}
            """
        )

    else:

        st.success(
            f"""
            Customer is likely to stay.

            Churn Probability: {probability:.2%}
            """
        )

    st.progress(float(probability))

    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )