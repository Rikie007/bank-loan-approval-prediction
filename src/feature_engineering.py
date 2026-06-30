"""
Feature Engineering Module
==========================
Creates new derived features, performs feature selection,
and saves the processed dataset.
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from src.data_loader import PROCESSED_DATA_PATH


def create_features(df):
    """
    Create new derived features from existing columns.

    New features:
    - debt_to_income_ratio: Outstanding debt relative to income
    - expense_to_income_ratio: Annual expenses relative to income
    - existing_loan_burden: Existing loan amount relative to income
    - savings_proxy: Estimated annual savings
    - net_worth_indicator: Composite financial health score
    - credit_risk_flag: Composite risk indicator

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with new features added.
    """
    df = df.copy()
    print("\n🔨 Creating new features...")

    # 1. Debt-to-Income Ratio
    df["debt_to_income_ratio"] = df["Outstanding_Debt"] / (df["Annual_Income"] + 1)
    print("   ↳ debt_to_income_ratio = Outstanding_Debt / Annual_Income")

    # 2. Expense-to-Income Ratio
    df["expense_to_income_ratio"] = (df["Monthly_Expenses"] * 12) / (df["Annual_Income"] + 1)
    print("   ↳ expense_to_income_ratio = (Monthly_Expenses × 12) / Annual_Income")

    # 3. Existing Loan Burden
    df["existing_loan_burden"] = df["Total_Existing_Loan_Amount"] / (df["Annual_Income"] + 1)
    print("   ↳ existing_loan_burden = Total_Existing_Loan_Amount / Annual_Income")

    # 4. Savings Proxy (estimated disposable income)
    df["savings_proxy"] = (
        df["Annual_Income"]
        - (df["Monthly_Expenses"] * 12)
        - df["Outstanding_Debt"]
    )
    print("   ↳ savings_proxy = Income - Expenses - Debt")

    # 5. Net Worth Indicator (composite financial health)
    df["net_worth_indicator"] = (
        df["Annual_Income"] * df["Credit_Score"]
        / (df["Outstanding_Debt"] + 1)
    )
    print("   ↳ net_worth_indicator = (Income × Credit_Score) / (Debt + 1)")

    # 6. Credit Risk Flag (composite risk)
    # Higher credit score + loan history = lower risk → higher value
    # Higher default risk = higher risk → subtracted
    df["credit_risk_flag"] = (
        df["Credit_Score"] / 900  # normalize to 0-1
        + df["Loan_History"]       # 0 or 1
        - df["Default_Risk"]       # 0 to 1
    )
    print("   ↳ credit_risk_flag = (CreditScore/900) + LoanHistory - DefaultRisk")

    # Replace any infinities with 0
    df.replace([np.inf, -np.inf], 0, inplace=True)

    print(f"   ↳ Total features after engineering: {df.shape[1]}")
    return df


def get_feature_importance(X, y, top_n=20):
    """
    Calculate feature importance using a Random Forest.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    top_n : int
        Number of top features to return.

    Returns
    -------
    pd.DataFrame
        Feature importance ranking with columns ['feature', 'importance'].
    """
    print(f"\n📊 Computing feature importance (top {top_n})...")

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print(importance_df.head(top_n).to_string(index=False))
    return importance_df


def select_features(X, y, importance_threshold=0.01):
    """
    Select features based on importance threshold.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    importance_threshold : float
        Minimum importance score to keep a feature.

    Returns
    -------
    tuple of (pd.DataFrame, list)
        Filtered feature matrix and list of selected feature names.
    """
    importance_df = get_feature_importance(X, y, top_n=len(X.columns))

    selected = importance_df[importance_df["importance"] >= importance_threshold]["feature"].tolist()
    dropped = importance_df[importance_df["importance"] < importance_threshold]["feature"].tolist()

    if dropped:
        print(f"\n🗑️  Dropping {len(dropped)} low-importance features: {dropped}")
    else:
        print(f"\n✅ All {len(selected)} features kept (all above threshold)")

    return X[selected], selected


def save_processed_data(df, filepath=None):
    """
    Save the processed dataset to CSV.

    Parameters
    ----------
    df : pd.DataFrame
    filepath : str, optional
        Output path. Defaults to data/processed/loan_processed.csv.
    """
    if filepath is None:
        filepath = PROCESSED_DATA_PATH

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"\n💾 Processed data saved to: {filepath}")
    print(f"   ↳ Shape: {df.shape}")


def feature_engineering_pipeline(df, target_col="Loan_Amount_Requested", save=True):
    """
    Run the full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame.
    target_col : str
        Target column name.
    save : bool
        Whether to save the processed data.

    Returns
    -------
    pd.DataFrame
        Feature-engineered DataFrame.
    """
    print("\n" + "=" * 60)
    print("🔨 FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Create new features
    df = create_features(df)

    # Save if requested
    if save:
        save_processed_data(df)

    print(f"\n✅ Feature engineering complete. Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    from data_loader import load_data
    from preprocessing import preprocess_pipeline

    df = load_data()
    df_processed, _, _ = preprocess_pipeline(df)
    df_engineered = feature_engineering_pipeline(df_processed)
    print(df_engineered.head())
