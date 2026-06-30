"""
Bank Loan Approval Prediction — Main Pipeline
===============================================
CLI entry point that runs the full ML pipeline end-to-end:
  1. Load data
  2. Filter approved loans
  3. Preprocess
  4. Feature engineer
  5. Train all 7 models
  6. Evaluate & compare
  7. Save best model

Usage:
    python main.py
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data, get_approved_data, inspect_data
from src.preprocessing import preprocess_pipeline
from src.feature_engineering import feature_engineering_pipeline
from src.model_training import training_pipeline
from src.evaluation import evaluation_pipeline


def main():
    """Run the complete ML pipeline."""
    start_time = time.time()

    print("=" * 60)
    print("🏦 BANK LOAN APPROVAL PREDICTION")
    print("   Maximum Loan Amount Predictor")
    print("=" * 60)

    # ── Step 1: Load Data ──────────────────────────────────────────────────
    print("\n📂 STEP 1/6: Loading Data")
    df = load_data()
    inspect_data(df)

    # ── Step 2: Filter Approved Loans ──────────────────────────────────────
    print("\n🔍 STEP 2/6: Filtering Approved Loans")
    approved_df = get_approved_data(df)

    # ── Step 3: Preprocess ─────────────────────────────────────────────────
    print("\n⚙️  STEP 3/6: Preprocessing (unscaled)")
    processed_df, encoders, _ = preprocess_pipeline(
        approved_df,
        target_col="Loan_Amount_Requested",
        scale=False
    )

    # ── Step 4: Feature Engineering ────────────────────────────────────────
    print("\n🔨 STEP 4/6: Feature Engineering")
    engineered_df = feature_engineering_pipeline(
        processed_df,
        target_col="Loan_Amount_Requested",
        save=False
    )

    # ── Step 4b: Scale Features ───────────────────────────────────────────
    print("\n⚖️  STEP 4b/6: Scaling all features")
    from src.preprocessing import scale_features
    scaled_df, scaler = scale_features(engineered_df, target_col="Loan_Amount_Requested")
    
    from src.feature_engineering import save_processed_data
    save_processed_data(scaled_df)

    # ── Step 5: Model Training ─────────────────────────────────────────────
    print("\n🚀 STEP 5/6: Training 7 Models")
    pipeline_results = training_pipeline(
        scaled_df,
        target_col="Loan_Amount_Requested",
        tune=True,
        scaler=scaler,
        encoders=encoders
    )

    # ── Step 6: Evaluation ─────────────────────────────────────────────────
    print("\n📊 STEP 6/6: Evaluation & Visualization")
    comparison_df = evaluation_pipeline(pipeline_results, save_plots=True)

    # ── Summary ────────────────────────────────────────────────────────────
    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("🎉 PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\n⏱️  Total time: {total_time:.1f} seconds")
    print(f"📊 Dataset: {df.shape[0]:,} total rows → {approved_df.shape[0]:,} approved loans used")
    print(f"🔢 Features: {len(pipeline_results['feature_names'])} features used")
    print(f"🏆 Best model: {pipeline_results['best_model_name']}")
    print(f"📈 Best R² Score: {pipeline_results['best_score']:.4f}")
    print(f"💾 Model saved to: {pipeline_results['model_path']}")
    print(f"\n📋 Model Comparison:")
    print(comparison_df.to_string(index=False))
    print(f"\n🖥️  To launch the Streamlit app:")
    print(f"   streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
