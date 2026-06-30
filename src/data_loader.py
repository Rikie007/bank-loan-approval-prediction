"""
Data Loader Module
==================
Handles loading the raw loan dataset, basic inspection,
and filtering for approved loans (regression training subset).
"""

import os
import pandas as pd


# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Loan Dataset.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "loan_processed.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")


def load_data(filepath=None, drop_id=True):
    """
    Load the raw loan dataset from CSV.

    Parameters
    ----------
    filepath : str, optional
        Path to the CSV file. Defaults to data/raw/Loan Dataset.csv.
    drop_id : bool, default True
        Whether to drop the Applicant_ID column.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    if filepath is None:
        filepath = RAW_DATA_PATH

    print(f"📂 Loading data from: {filepath}")
    df = pd.read_csv(filepath)

    if drop_id and "Applicant_ID" in df.columns:
        df = df.drop(columns=["Applicant_ID"])
        print("   ↳ Dropped 'Applicant_ID' column")

    print(f"   ↳ Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   ↳ Target distribution:\n{df['Loan_Approval_Status'].value_counts().to_string()}")
    print(f"   ↳ Missing values: {df.isnull().sum().sum()}")

    return df


def get_approved_data(df):
    """
    Filter the dataset to only approved loans (Loan_Approval_Status == 1).
    This subset is used to train the regression model that predicts
    the maximum loan amount a person can get.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with Loan_Approval_Status column.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only approved loans.
    """
    approved = df[df["Loan_Approval_Status"] == 1].copy()
    print(f"\n✅ Approved loans subset: {approved.shape[0]:,} rows "
          f"({approved.shape[0]/len(df)*100:.1f}% of total)")
    return approved


def inspect_data(df):
    """
    Print a comprehensive summary of the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect.
    """
    print("\n" + "=" * 60)
    print("📊 DATASET INSPECTION")
    print("=" * 60)

    print(f"\n🔢 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    print("\n📋 Data Types:")
    print(df.dtypes.value_counts().to_string())

    print("\n📋 Column Info:")
    for col in df.columns:
        dtype = df[col].dtype
        n_unique = df[col].nunique()
        n_null = df[col].isnull().sum()
        null_pct = (n_null / len(df)) * 100
        print(f"   {col:<35} | {str(dtype):<10} | "
              f"Unique: {n_unique:<6} | Null: {n_null} ({null_pct:.1f}%)")

    print("\n📈 Numerical Summary:")
    print(df.describe().round(2).to_string())

    print("\n📊 Categorical Columns:")
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        print(f"\n   {col}: {df[col].unique()[:10]}")

    return df


if __name__ == "__main__":
    df = load_data()
    inspect_data(df)
    approved = get_approved_data(df)
