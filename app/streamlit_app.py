"""
🏦 Bank Loan Approval Predictor - Streamlit App
Predicts the MAXIMUM loan amount a person can get,
then compares it with their desired amount.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─────────────────────────── PAGE CONFIG ───────────────────────────
st.set_page_config(
    page_title="Bank Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── CUSTOM CSS ────────────────────────────
st.markdown(
    """
    <style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global dark theme overrides ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #161b33 50%, #1a1a2e 100%);
        font-family: 'Inter', sans-serif;
    }

    /* ── Header styling ── */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 50%, #7b2ff7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #a0aec0;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* ── Glassmorphism card ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.8rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25);
    }

    /* ── Result cards ── */
    .result-approved {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.08) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
    }
    .result-rejected {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.08) 100%);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
    }

    .big-emoji { font-size: 4rem; }

    .result-text {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .approved-text { color: #10b981; }
    .rejected-text { color: #ef4444; }

    .max-loan {
        font-size: 1.6rem;
        font-weight: 600;
        color: #60a5fa;
        margin: 0.8rem 0;
    }
    .suggestion {
        color: #fbbf24;
        font-size: 1rem;
        margin-top: 0.8rem;
        font-weight: 400;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
    }
    [data-testid="stSidebar"] .stMarkdown p {
        color: #d1d5db;
    }

    /* ── Fade-in animation ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #818cf8;
        margin-bottom: 0.6rem;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid rgba(129, 140, 248, 0.2);
    }

    /* ── Metric card ── */
    .metric-row {
        display: flex;
        justify-content: space-around;
        gap: 1rem;
        margin-top: 1rem;
    }
    .metric-card {
        flex: 1;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-label { color: #9ca3af; font-size: 0.85rem; }
    .metric-value { color: #f9fafb; font-size: 1.4rem; font-weight: 700; }

    /* ── Button styling ── */
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
    }
    .stFormSubmitButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────── MODEL LOADING ─────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")
COMPARISON_CSV = os.path.join(os.path.dirname(__file__), "..", "plots", "model_comparison.csv")


@st.cache_resource
def load_model_bundle():
    """Load the saved best model bundle from disk."""
    try:
        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict) and "model" in bundle:
            return bundle, None
        return {"model": bundle, "scaler": None, "encoders": {}}, None
    except FileNotFoundError:
        return None, "Model file not found. Please train the model first."
    except Exception as e:
        return None, f"Error loading model: {e}"


bundle, model_error = load_model_bundle()
if bundle is not None:
    model = bundle["model"]
    scaler = bundle["scaler"]
    encoders = bundle["encoders"]
else:
    model, scaler, encoders = None, None, None

# ─────────────────────────── SIDEBAR ───────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 About")
    st.markdown(
        """
        <div class='glass-card'>
        <p style='color:#d1d5db; font-size:0.95rem;'>
        <strong style='color:#818cf8;'>Unique Approach:</strong><br>
        Instead of a simple approve/reject classifier, our model predicts the
        <strong style='color:#60a5fa;'>maximum loan amount</strong> you are
        eligible for based on your financial profile.<br><br>
        We then compare your <em>desired</em> amount against the predicted
        maximum to determine approval.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("## 📊 Model Info")
    if model is not None:
        model_name = type(model).__name__
        st.success(f"Model loaded: **{model_name}**")
        if hasattr(model, "feature_names_in_"):
            st.caption(f"Features: {len(model.feature_names_in_)}")
        if hasattr(model, "n_estimators"):
            st.caption(f"Estimators: {model.n_estimators}")
        if scaler is not None:
            st.caption("Scaler: StandardScaler loaded")
        if encoders:
            st.caption(f"Encoders: {len(encoders)} LabelEncoders loaded")
    else:
        st.warning(model_error or "Model not loaded.")

    st.markdown("---")
    st.markdown("## 📈 Model Comparison")
    try:
        comparison_df = pd.read_csv(COMPARISON_CSV)
        st.dataframe(comparison_df, use_container_width=True)
    except FileNotFoundError:
        st.info("Model comparison table not available yet.")
    except Exception as exc:
        st.info(f"Could not load comparison table: {exc}")

# ─────────────────────────── MAIN CONTENT ──────────────────────────
st.markdown("<h1 class='main-title'>🏦 Bank Loan Approval Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Find out the maximum loan you can get!</p>", unsafe_allow_html=True)

# ─────────────────────────── INPUT FORM ────────────────────────────
with st.form("loan_form"):

    # ── Row 1: Personal Information ──
    st.markdown("<div class='section-header'>👤 Personal Information</div>", unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    with p1:
        age = st.slider("Age", 18, 65, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
    with p2:
        marital_status = st.selectbox("Marital Status", ["Married", "Single"])
        dependents = st.slider("Dependents", 0, 5, 0)
    with p3:
        education = st.selectbox("Education", ["High School", "Graduate", "Postgraduate"])
        residential_status = st.selectbox("Residential Status", ["Own", "Rent", "Mortgage"])

    st.markdown("")

    # ── Row 2: Employment & Income ──
    st.markdown("<div class='section-header'>💼 Employment & Income</div>", unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    with e1:
        employment_status = st.selectbox("Employment Status", ["Employed", "Self-Employed", "Unemployed"])
        occupation_type = st.selectbox("Occupation Type", ["Salaried", "Business", "Freelancer", "Other"])
    with e2:
        annual_income = st.number_input("Annual Income (₹)", min_value=10000, max_value=500000, value=50000, step=1000)
        monthly_expenses = st.number_input("Monthly Expenses (₹)", min_value=500, max_value=50000, value=3000, step=500)
    with e3:
        city_town = st.selectbox("City / Town", ["Urban", "Suburban", "Rural"])
        bank_account_history = st.slider("Bank Account History (years)", 0, 30, 5)

    st.markdown("")

    # ── Row 3: Credit & Debt ──
    st.markdown("<div class='section-header'>💳 Credit & Debt Profile</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        credit_score = st.slider("Credit Score", 300, 900, 650)
        existing_loans = st.slider("Existing Loans", 0, 10, 0)
    with c2:
        total_existing_loan_amount = st.number_input("Total Existing Loan Amount (₹)", min_value=0, max_value=500000, value=0, step=1000)
        outstanding_debt = st.number_input("Outstanding Debt (₹)", min_value=0, max_value=500000, value=0, step=1000)
    with c3:
        loan_history = st.selectbox("Loan History", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        default_risk = st.slider("Default Risk", 0.0, 1.0, 0.3, step=0.01)

    st.markdown("")

    # ── Row 4: Loan Details ──
    st.markdown("<div class='section-header'>📝 Loan Details</div>", unsafe_allow_html=True)
    l1, l2, l3 = st.columns(3)
    with l1:
        loan_purpose = st.selectbox("Loan Purpose", ["Home", "Vehicle", "Personal", "Education", "Business"])
        loan_type = st.selectbox("Loan Type", ["Secured", "Unsecured"])
    with l2:
        loan_term = st.slider("Loan Term (months)", 12, 360, 120)
        interest_rate = st.slider("Interest Rate (%)", 1.0, 20.0, 8.0, step=0.1)
    with l3:
        co_applicant = st.selectbox("Co-Applicant", ["Yes", "No"])
        transaction_frequency = st.slider("Transaction Frequency (per month)", 1, 50, 15)

    st.markdown("")

    # ── Desired Loan Amount (prominent) ──
    st.markdown("<div class='section-header'>🎯 Your Desired Loan Amount</div>", unsafe_allow_html=True)
    desired_loan_amount = st.number_input(
        "How much loan do you want? (₹)",
        min_value=1000,
        max_value=500000,
        value=25000,
        step=1000,
    )

    submitted = st.form_submit_button("🔍  Check Eligibility")


# ─────────────────── PREPROCESSING & PREDICTION ───────────────────
def preprocess_input(data: dict) -> pd.DataFrame:
    """
    Replicate the training-time preprocessing pipeline so the
    single-row input DataFrame matches what the model expects.
    """
    df = pd.DataFrame([data])

    # 1. Ordinal encode Education
    edu_map = {"High School": 0, "Graduate": 1, "Postgraduate": 2}
    df["Education"] = df["Education"].map(edu_map)

    # 2. Binary / label encode using the saved encoders
    if encoders:
        for col, le in encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))
    else:
        # Fallback manual encoding if encoders are missing
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
        df["Marital_Status"] = df["Marital_Status"].map({"Married": 1, "Single": 0})
        df["Co-Applicant"] = df["Co-Applicant"].map({"Yes": 1, "No": 0})
        df["Loan_Type"] = df["Loan_Type"].map({"Secured": 0, "Unsecured": 1})

    # 3. Engineered features (computed on unscaled variables to match new pipeline!)
    df["debt_to_income_ratio"] = df["Outstanding_Debt"] / (df["Annual_Income"] + 1)
    df["expense_to_income_ratio"] = (df["Monthly_Expenses"] * 12) / (df["Annual_Income"] + 1)
    df["existing_loan_burden"] = df["Total_Existing_Loan_Amount"] / (df["Annual_Income"] + 1)
    df["savings_proxy"] = df["Annual_Income"] - (df["Monthly_Expenses"] * 12) - df["Outstanding_Debt"]
    df["net_worth_indicator"] = (df["Annual_Income"] * df["Credit_Score"]) / (df["Outstanding_Debt"] + 1)
    df["credit_risk_flag"] = (df["Credit_Score"] / 900) + df["Loan_History"] - df["Default_Risk"]

    # 4. One-hot encode multi-class categoricals (drop_first to match training)
    multi_class_cols = [
        "Employment_Status",
        "Occupation_Type",
        "Residential_Status",
        "City/Town",
        "Loan_Purpose",
        "Loan_Type",
    ]
    df = pd.get_dummies(df, columns=multi_class_cols, drop_first=True)

    # 5. Align columns to what the model expects
    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
        df = df.reindex(columns=expected_cols, fill_value=0)

    return df


# ─────────────────────────── ON SUBMIT ─────────────────────────────
if submitted:
    if model is None:
        st.error("⚠️ Model is not loaded. Please ensure the model file exists at the expected path.")
    else:
        # Build raw input dictionary (column names must match training data)
        raw_input = {
            "Age": age,
            "Gender": gender,
            "Marital_Status": marital_status,
            "Dependents": dependents,
            "Education": education,
            "Employment_Status": employment_status,
            "Occupation_Type": occupation_type,
            "Residential_Status": residential_status,
            "City/Town": city_town,
            "Annual_Income": annual_income,
            "Monthly_Expenses": monthly_expenses,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "Total_Existing_Loan_Amount": total_existing_loan_amount,
            "Outstanding_Debt": outstanding_debt,
            "Loan_History": loan_history,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose,
            "Interest_Rate": interest_rate,
            "Loan_Type": loan_type,
            "Co-Applicant": co_applicant,
            "Bank_Account_History": bank_account_history,
            "Transaction_Frequency": transaction_frequency,
            "Default_Risk": default_risk,
        }

        try:
            # 1. Preprocess raw input
            input_df = preprocess_input(raw_input)
            
            # 2. Scale inputs using the fitted scaler
            if scaler is not None:
                scaled_values = scaler.transform(input_df)
                input_df_scaled = pd.DataFrame(scaled_values, columns=input_df.columns)
            else:
                input_df_scaled = input_df

            # 3. Predict raw maximum loan
            predicted_max = float(model.predict(input_df_scaled)[0])
            
            # ── 🚨 Apply Business Rules & Common Sense Constraints ──
            rejection_reason = None
            
            # Constraint 1: Credit Score Hard Floor
            if credit_score < 500:
                predicted_max = 0.0
                rejection_reason = "Credit Score is below the minimum floor of 500."
                
            # Constraint 2: Credit-based Loan-to-Income (LTI) Cap (Max 40% based on dataset)
            max_lti_ratio = 0.40
            if credit_score < 600:
                max_lti_ratio = 0.15      # 15% cap for poor credit
            elif credit_score < 700:
                max_lti_ratio = 0.25      # 25% cap for fair credit
            elif credit_score < 800:
                max_lti_ratio = 0.35      # 35% cap for good credit
                
            income_cap = annual_income * max_lti_ratio
            
            # Constraint 3: Debt-to-Income (DTI) Leverage Cap
            monthly_income = annual_income / 12
            dti = monthly_expenses / (monthly_income + 1)
            
            if dti > 0.50:
                income_cap = min(income_cap, annual_income * 0.10)
                if rejection_reason is None:
                    rejection_reason = "High DTI ratio (monthly expenses exceed 50% of monthly income)."
            elif dti > 0.40:
                income_cap = min(income_cap, annual_income * 0.20)
                
            # Constraint 4: Outstanding Debt relative to Income
            debt_to_income = outstanding_debt / (annual_income + 1)
            if debt_to_income > 0.60:
                income_cap = min(income_cap, annual_income * 0.10)
                if rejection_reason is None:
                    rejection_reason = "High outstanding debt relative to annual income (exceeds 60%)."
                    
            # Constraint 5: Extrapolation for High Incomes (since model is trained on max income of 150k)
            if annual_income > 150000:
                scale_factor = annual_income / 150000
                predicted_max = predicted_max * scale_factor
                
            # Apply caps if credit score is valid
            if credit_score >= 500:
                predicted_max = min(predicted_max, income_cap)
            else:
                predicted_max = 0.0

            # Clamp negatives and round to nearest ₹100
            predicted_max = max(predicted_max, 0.0)
            predicted_max = round(predicted_max, -2)

            approved = (desired_loan_amount <= predicted_max) and (predicted_max > 0)

            st.markdown("---")

            # ── Result Card ──
            if approved:
                st.balloons()
                st.markdown(
                    f"""
                    <div class='result-approved'>
                        <div class='big-emoji'>✅</div>
                        <div class='result-text approved-text'>LOAN APPROVED!</div>
                        <div class='max-loan'>Maximum Loan You Can Get: ₹{predicted_max:,.0f}</div>
                        <p style='color:#9ca3af;'>Your requested amount of
                        <strong style='color:#10b981;'>₹{desired_loan_amount:,}</strong>
                        is within your eligibility.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                reason_html = f"<p style='color:#f87171; font-size:0.95rem; margin-top:0.4rem;'>⚠️ Reason: {rejection_reason}</p>" if rejection_reason else ""
                st.markdown(
                    f"""
                    <div class='result-rejected'>
                        <div class='big-emoji'>❌</div>
                        <div class='result-text rejected-text'>LOAN REJECTED</div>
                        <div class='max-loan'>Maximum Loan You Can Get: ₹{predicted_max:,.0f}</div>
                        {reason_html}
                        <p style='color:#9ca3af;'>Your requested amount of
                        <strong style='color:#ef4444;'>₹{desired_loan_amount:,}</strong>
                        exceeds your eligibility.</p>
                        <p class='suggestion'>💡 Try reducing your loan amount to
                        <strong>₹{predicted_max:,.0f}</strong> or improve your credit score / reduce outstanding debt.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ── Metrics Row ──
            ratio = min(desired_loan_amount / max(predicted_max, 1) * 100, 100)
            gap = predicted_max - desired_loan_amount

            st.markdown("")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Desired Amount", f"₹{desired_loan_amount:,}")
            with m2:
                st.metric("Predicted Max", f"₹{predicted_max:,.0f}")
            with m3:
                delta_color = "normal" if gap >= 0 else "inverse"
                st.metric("Headroom", f"₹{gap:,.0f}", delta=f"{'✅' if gap >= 0 else '⚠️'}", delta_color=delta_color)

            # ── Progress Bar ──
            st.markdown("")
            st.caption("Desired vs. Maximum Eligible Amount")
            st.progress(min(ratio / 100, 1.0))
            st.caption(f"{ratio:.1f}% of your maximum eligibility used")

        except Exception as exc:
            st.error(f"⚠️ Prediction failed: {exc}")
            st.info(
                "This may happen if the model bundle features or scaling parameters mismatch. "
                "Please run main.py to train and export the updated bundle."
            )

# ─────────────────────────── FOOTER ────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#6b7280; font-size:0.85rem;'>"
    "Built with ❤️ using Streamlit &bull; Bank Loan Approval Predictor v1.0"
    "</p>",
    unsafe_allow_html=True,
)
