"""
app/streamlit_app.py
=====================
Credit Risk Scoring App — Loan Officer Interface
Run: streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.explainability.shap_utils import get_explainer, explain_single, plain_language_reasons

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Scorer",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Credit Risk Scorer — Thin-File Borrower Edition")
st.caption("Powered by LightGBM + SHAP | Aligned with RBI Account Aggregator Framework")

# ------------------------------------------------------------------
# Load model  (TODO: update path after training)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open("models/lgbm_credit_model.pkl", "rb") as f:
        return pickle.load(f)

# ------------------------------------------------------------------
# Sidebar — applicant input
# ------------------------------------------------------------------
st.sidebar.header("Applicant Details")

income = st.sidebar.number_input("Annual Income (₹)", min_value=0, value=300000, step=10000)
loan_amount = st.sidebar.number_input("Loan Amount Requested (₹)", min_value=0, value=500000, step=10000)
annuity = st.sidebar.number_input("Monthly EMI / Annuity (₹)", min_value=0, value=25000, step=1000)
age = st.sidebar.slider("Applicant Age (years)", 18, 70, 35)
employment_years = st.sidebar.slider("Years Employed", 0, 40, 5)
has_bureau_score = st.sidebar.checkbox("Has CIBIL / Bureau Score?", value=False)

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
education = st.sidebar.selectbox("Education", [
    "Secondary / Secondary special",
    "Higher education",
    "Lower secondary",
    "Academic degree"
])
owns_car = st.sidebar.checkbox("Owns a car?", value=False)
owns_realty = st.sidebar.checkbox("Owns property?", value=False)

# ------------------------------------------------------------------
# Predict button
# ------------------------------------------------------------------
if st.sidebar.button("Calculate Risk Score", type="primary"):

    # Build feature row  (TODO: match exactly to SELECTED_FEATURES after training)
    input_data = {
        'AMT_INCOME_TOTAL': income,
        'AMT_CREDIT': loan_amount,
        'AMT_ANNUITY': annuity,
        'AMT_GOODS_PRICE': loan_amount * 0.9,
        'DAYS_BIRTH': -(age * 365),
        'DAYS_EMPLOYED': -(employment_years * 365),
        'is_currently_employed': int(employment_years > 0),
        'income_per_day_employed': income / (employment_years * 365 + 1),
        'age_years': age,
        'employment_ratio': employment_years / (age + 1),
        'loan_to_income': loan_amount / (income + 1),
        'annuity_to_income': annuity * 12 / (income + 1),
        'credit_to_goods': loan_amount / (loan_amount * 0.9 + 1),
        'is_thin_file': int(not has_bureau_score),
        'n_bureau_scores': 2 if has_bureau_score else 0,
        'ext_source_mean': 0.5 if has_bureau_score else 0.0,
        'total_documents_provided': 3,
        'NAME_CONTRACT_TYPE': 0,
        'CODE_GENDER': 0 if gender == "Male" else 1,
        'NAME_INCOME_TYPE': 0,
        'NAME_EDUCATION_TYPE': ["Secondary / Secondary special",
                                 "Higher education",
                                 "Lower secondary",
                                 "Academic degree"].index(education),
        'NAME_FAMILY_STATUS': 0,
        'REGION_RATING_CLIENT': 2,
        'REG_CITY_NOT_WORK_CITY': 0,
        'FLAG_OWN_CAR': int(owns_car),
        'FLAG_OWN_REALTY': int(owns_realty),
    }

    X_input = pd.DataFrame([input_data])

    col1, col2 = st.columns([1, 1])

    # --- Score display ---
    with col1:
        st.subheader("Risk Assessment")

        # TODO: replace with model.predict_proba after loading model
        # model = load_model()
        # prob_default = model.predict_proba(X_input)[0][1]
        prob_default = 0.35   # placeholder — remove after training

        credit_score = int((1 - prob_default) * 100)
        risk_label = "Low Risk" if prob_default < 0.3 else ("Medium Risk" if prob_default < 0.6 else "High Risk")
        recommendation = "✅ Approve" if prob_default < 0.4 else "❌ Decline"

        st.metric("Credit Score (0–100)", credit_score)
        st.metric("Default Probability", f"{prob_default:.1%}")
        st.metric("Risk Category", risk_label)
        st.subheader(recommendation)

        if not has_bureau_score:
            st.info("🔍 Thin-file applicant: scored using alternative data only (no bureau history)")

    # --- Explanation display ---
    with col2:
        st.subheader("Why this score?")

        # TODO: plug in real SHAP values after model is trained
        # explainer = get_explainer(model, X_background)
        # sv, base = explain_single(explainer, X_input, plot=False)
        # risk_factors, protect_factors = plain_language_reasons(sv, list(X_input.columns))

        # Placeholder explanations
        risk_factors = [
            "⚠️  Loan To Income ratio is high (+0.18)",
            "⚠️  No external bureau score available (+0.12)",
        ]
        protect_factors = [
            "✅  Long employment tenure reduces risk (−0.09)",
            "✅  Owns property, lower flight risk (−0.06)",
        ]

        st.markdown("**Factors that increased risk:**")
        for r in risk_factors:
            st.markdown(r)

        st.markdown("**Factors that reduced risk:**")
        for p in protect_factors:
            st.markdown(p)

else:
    st.info("👈 Fill in applicant details in the sidebar and click **Calculate Risk Score**")
    st.markdown("""
    ### About this tool
    This scorer uses **LightGBM + SHAP explainability** to assess default risk for applicants
    who may have no formal CIBIL credit history — aligned with India's **RBI Account Aggregator framework**.

    Every decision comes with a plain-language explanation of the top factors, so loan officers
    can communicate reasons to applicants transparently.
    """)
