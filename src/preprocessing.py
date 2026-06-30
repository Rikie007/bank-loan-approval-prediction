"""
Preprocessing Module
====================
Handles missing values, outlier treatment, encoding categorical features,
and scaling numerical features for the loan approval dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import warnings

warnings.filterwarnings("ignore")


# ── Column Definitions ─────────────────────────────────────────────────────────

NUMERICAL_COLS = [
    "Age", "Dependents", "Annual_Income", "Monthly_Expenses",
    "Credit_Score", "Existing_Loans", "Total_Existing_Loan_Amount",
    "Outstanding_Debt", "Loan_History", "Loan_Amount_Requested",
    "Loan_Term", "Interest_Rate", "Bank_Account_History",
    "Transaction_Frequency", "Default_Risk"
]

CATEGORICAL_COLS = [
    "Gender", "Marital_Status", "Education", "Employment_Status",
    "Occupation_Type", "Residential_Status", "City/Town",
    "Loan_Purpose", "Loan_Type", "Co-Applicant"
]

ORDINAL_COLS = {
    "Education": ["High School", "Graduate", "Postgraduate"]
}

TARGET_COL = "Loan_Amount_Requested"
STATUS_COL = "Loan_Approval_Status"

# Columns to drop before training
DROP_COLS = ["Applicant_ID"]


def handle_missing_values(df):
    """
    Fill missing values:
    - Numerical columns: median
    - Categorical columns: mode

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with missing values handled.
    """
    df = df.copy()
    missing_before = df.isnull().sum().sum()

    # Numerical: fill with median
    num_cols = [c for c in NUMERICAL_COLS if c in df.columns]
    for col in num_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)

    # Categorical: fill with mode
    cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)

    missing_after = df.isnull().sum().sum()
    print(f"🔧 Missing values: {missing_before} → {missing_after}")

    return df


def handle_outliers(df, columns=None, method="iqr", factor=1.5):
    """
    Cap outliers using IQR method (winsorization).

    Parameters
    ----------
    df : pd.DataFrame
    columns : list, optional
        Columns to check for outliers. Defaults to key numerical columns.
    method : str
        Outlier detection method. Currently supports 'iqr'.
    factor : float
        IQR multiplier for bounds.

    Returns
    -------
    pd.DataFrame
        DataFrame with outliers capped.
    """
    df = df.copy()
    if columns is None:
        columns = ["Annual_Income", "Loan_Amount_Requested",
                    "Outstanding_Debt", "Monthly_Expenses",
                    "Total_Existing_Loan_Amount"]

    columns = [c for c in columns if c in df.columns]
    total_capped = 0

    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR

        n_capped = ((df[col] < lower) | (df[col] > upper)).sum()
        total_capped += n_capped

        df[col] = df[col].clip(lower=lower, upper=upper)

    print(f"🔧 Outliers capped: {total_capped} values across {len(columns)} columns")
    return df


def encode_features(df, fit_encoders=None):
    """
    Encode categorical features:
    - Ordinal encoding for Education (High School < Graduate < Postgraduate)
    - Label encoding for binary categorical columns
    - One-hot encoding for multi-class categorical columns

    Parameters
    ----------
    df : pd.DataFrame
    fit_encoders : dict, optional
        Pre-fitted encoders (for transform-only mode). If None, fit new ones.

    Returns
    -------
    tuple of (pd.DataFrame, dict)
        Encoded DataFrame and dictionary of fitted encoders.
    """
    df = df.copy()
    encoders = fit_encoders if fit_encoders else {}

    # 1. Ordinal encoding for Education
    if "Education" in df.columns:
        edu_map = {"High School": 0, "Graduate": 1, "Postgraduate": 2}
        df["Education"] = df["Education"].map(edu_map)
        print("   ↳ Education: ordinal encoded (0=HS, 1=Grad, 2=PG)")

    # 2. Binary encoding for binary columns
    binary_cols = []
    for col in CATEGORICAL_COLS:
        if col in df.columns and col != "Education":
            if df[col].nunique() <= 2:
                binary_cols.append(col)

    for col in binary_cols:
        if fit_encoders and col in fit_encoders:
            le = fit_encoders[col]
            df[col] = le.transform(df[col].astype(str))
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    if binary_cols:
        print(f"   ↳ Binary encoded: {binary_cols}")

    # 3. One-hot encoding for multi-class columns
    multi_cols = [c for c in CATEGORICAL_COLS
                  if c in df.columns and c != "Education" and c not in binary_cols]

    if multi_cols:
        df = pd.get_dummies(df, columns=multi_cols, drop_first=True, dtype=int)
        print(f"   ↳ One-hot encoded: {multi_cols}")

    print(f"🔧 Encoding complete. Shape: {df.shape}")
    return df, encoders


def scale_features(df, target_col=None, scaler=None, exclude_cols=None):
    """
    Scale numerical features using StandardScaler.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str, optional
        Target column to exclude from scaling.
    scaler : StandardScaler, optional
        Pre-fitted scaler. If None, fit a new one.
    exclude_cols : list, optional
        Additional columns to exclude from scaling.

    Returns
    -------
    tuple of (pd.DataFrame, StandardScaler)
        Scaled DataFrame and fitted scaler.
    """
    df = df.copy()
    if exclude_cols is None:
        exclude_cols = []

    # Identify numerical columns to scale
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_exclude = exclude_cols.copy()
    if target_col and target_col in num_cols:
        cols_to_exclude.append(target_col)
    if STATUS_COL in num_cols:
        cols_to_exclude.append(STATUS_COL)

    scale_cols = [c for c in num_cols if c not in cols_to_exclude]

    if scaler is None:
        scaler = StandardScaler()
        df[scale_cols] = scaler.fit_transform(df[scale_cols])
        print(f"🔧 Fitted & scaled {len(scale_cols)} numerical columns")
    else:
        df[scale_cols] = scaler.transform(df[scale_cols])
        print(f"🔧 Transformed {len(scale_cols)} numerical columns (pre-fitted scaler)")

    return df, scaler


def preprocess_pipeline(df, target_col=TARGET_COL, fit_encoders=None, scaler=None, scale=True):
    """
    Run the preprocessing pipeline:
    1. Handle missing values
    2. Handle outliers
    3. Encode categorical features
    4. Scale numerical features (optional)

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    target_col : str
        Target column name (excluded from scaling).
    fit_encoders : dict, optional
        Pre-fitted encoders for transform mode.
    scaler : StandardScaler, optional
        Pre-fitted scaler for transform mode.
    scale : bool, default True
        Whether to scale numerical features.

    Returns
    -------
    tuple of (pd.DataFrame, dict, StandardScaler or None)
        Processed DataFrame, encoders dict, and fitted scaler (or None).
    """
    print("\n" + "=" * 60)
    print("⚙️  PREPROCESSING PIPELINE")
    print("=" * 60)

    # Drop ID if present
    if "Applicant_ID" in df.columns:
        df = df.drop(columns=["Applicant_ID"])

    # Step 1: Missing values
    df = handle_missing_values(df)

    # Step 2: Outliers
    df = handle_outliers(df)

    # Step 3: Encoding
    df, encoders = encode_features(df, fit_encoders=fit_encoders)

    # Step 4: Scaling (optional)
    if scale:
        df, scaler = scale_features(df, target_col=target_col, scaler=scaler)
    else:
        scaler = None
        print("   ↳ Scaling skipped as requested")

    print(f"\n✅ Preprocessing complete. Final shape: {df.shape}")
    return df, encoders, scaler


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    df_processed, encoders, scaler = preprocess_pipeline(df)
    print(df_processed.head())
