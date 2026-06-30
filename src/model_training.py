"""
Model Training Module
=====================
Trains 7 regression models to predict maximum loan amount,
performs hyperparameter tuning, and selects the best model.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import warnings

warnings.filterwarnings("ignore")

from src.data_loader import MODEL_DIR


# ── Model Definitions ──────────────────────────────────────────────────────────

def get_all_models():
    """
    Return a dictionary of all 7 regression models with default parameters.

    Returns
    -------
    dict
        {model_name: model_instance}
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, random_state=42, verbosity=0, n_jobs=-1
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=100, random_state=42, verbose=-1, n_jobs=-1
        ),
        "SVR": SVR(kernel="rbf"),
        "KNN": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    }


# ── Hyperparameter Search Spaces ──────────────────────────────────────────────

PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    },
    "LightGBM": {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 20, -1],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [31, 50, 70, 100],
        "subsample": [0.7, 0.8, 0.9, 1.0],
    },
}


def split_data(df, target_col="Loan_Amount_Requested", test_size=0.2, random_state=42):
    """
    Split data into train and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Processed dataset.
    target_col : str
        Name of the target column.
    test_size : float
        Proportion of test data.
    random_state : int
        Random seed.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    # Separate features and target
    X = df.drop(columns=[target_col], errors="ignore")

    # Also drop Loan_Approval_Status if present (it's our filter, not a feature)
    X = X.drop(columns=["Loan_Approval_Status"], errors="ignore")

    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"\n📊 Data Split:")
    print(f"   ↳ Training set: {X_train.shape[0]:,} samples")
    print(f"   ↳ Test set:     {X_test.shape[0]:,} samples")
    print(f"   ↳ Features:     {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test


def train_all_models(X_train, y_train, X_test, y_test):
    """
    Train all 7 regression models and collect results.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
        Feature matrices.
    y_train, y_test : pd.Series
        Target vectors.

    Returns
    -------
    dict
        {model_name: {"model": fitted_model, "train_time": seconds,
                       "predictions": y_pred}}
    """
    models = get_all_models()
    results = {}

    print("\n" + "=" * 60)
    print("🚀 TRAINING ALL 7 MODELS")
    print("=" * 60)

    for name, model in models.items():
        print(f"\n{'─' * 40}")
        print(f"🔄 Training: {name}")

        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "train_time": train_time,
            "predictions": y_pred,
        }

        print(f"   ↳ Training time: {train_time:.2f}s")

    print(f"\n✅ All {len(models)} models trained successfully!")
    return results


def tune_top_models(X_train, y_train, results, top_n=3, n_iter=20, cv=5):
    """
    Perform hyperparameter tuning on the top N models using RandomizedSearchCV.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    results : dict
        Training results from train_all_models.
    top_n : int
        Number of top models to tune.
    n_iter : int
        Number of random search iterations.
    cv : int
        Cross-validation folds.

    Returns
    -------
    dict
        Updated results with tuned models.
    """
    from sklearn.metrics import r2_score

    # Rank models by a quick R² estimate
    model_scores = {}
    for name, res in results.items():
        if name in PARAM_GRIDS:
            # Use a quick cross-validation score for ranking
            score = r2_score(
                y_train[:1000] if len(y_train) > 1000 else y_train,
                res["model"].predict(X_train[:1000] if len(X_train) > 1000 else X_train)
            )
            model_scores[name] = score

    # Sort and pick top models that have param grids
    top_models = sorted(model_scores, key=model_scores.get, reverse=True)[:top_n]

    print(f"\n" + "=" * 60)
    print(f"🎯 HYPERPARAMETER TUNING (Top {len(top_models)} models)")
    print("=" * 60)

    for name in top_models:
        if name not in PARAM_GRIDS:
            continue

        print(f"\n{'─' * 40}")
        print(f"🔧 Tuning: {name}")

        base_model = get_all_models()[name]
        param_grid = PARAM_GRIDS[name]

        search = RandomizedSearchCV(
            base_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="r2",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )

        start = time.time()
        search.fit(X_train, y_train)
        tune_time = time.time() - start

        print(f"   ↳ Best params: {search.best_params_}")
        print(f"   ↳ Best CV R²:  {search.best_score_:.4f}")
        print(f"   ↳ Tuning time: {tune_time:.2f}s")

        # Update results with tuned model
        results[name]["model"] = search.best_estimator_
        results[name]["best_params"] = search.best_params_
        results[name]["cv_score"] = search.best_score_

    return results


def get_best_model(results, X_test, y_test):
    """
    Select the best model based on R² score on the test set.

    Parameters
    ----------
    results : dict
        Training results.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test target.

    Returns
    -------
    tuple of (str, object, float)
        (best_model_name, best_model, best_r2_score)
    """
    from sklearn.metrics import r2_score

    best_name = None
    best_score = -np.inf
    best_model = None

    for name, res in results.items():
        y_pred = res["model"].predict(X_test)
        r2 = r2_score(y_test, y_pred)

        if r2 > best_score:
            best_score = r2
            best_name = name
            best_model = res["model"]

    print(f"\n🏆 Best Model: {best_name} (R² = {best_score:.4f})")
    return best_name, best_model, best_score


def save_model(model, scaler=None, encoders=None, model_name="best_model", directory=None):
    """
    Save a trained model and preprocessing bundle to disk using joblib.

    Parameters
    ----------
    model : object
        Trained model to save.
    scaler : StandardScaler, optional
        Fitted scaler.
    encoders : dict, optional
        Fitted encoders.
    model_name : str
        Filename (without extension).
    directory : str, optional
        Directory to save to. Defaults to models/.
    """
    if directory is None:
        directory = MODEL_DIR

    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, f"{model_name}.pkl")
    payload = {
        "model": model,
        "scaler": scaler,
        "encoders": encoders
    }
    joblib.dump(payload, filepath)
    print(f"💾 Model bundle (model + scaler + encoders) saved to: {filepath}")
    return filepath


def training_pipeline(df, target_col="Loan_Amount_Requested", tune=True, scaler=None, encoders=None):
    """
    Run the full training pipeline:
    1. Split data
    2. Train all 7 models
    3. Hyperparameter tuning on top 3
    4. Select and save best model

    Parameters
    ----------
    df : pd.DataFrame
        Processed and feature-engineered dataset (approved loans only).
    target_col : str
        Target column name.
    tune : bool
        Whether to perform hyperparameter tuning.
    scaler : StandardScaler, optional
        Fitted scaler.
    encoders : dict, optional
        Fitted encoders.

    Returns
    -------
    dict
        Complete results including all models, metrics, and best model info.
    """
    print("\n" + "=" * 60)
    print("🚀 MODEL TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Split
    X_train, X_test, y_train, y_test = split_data(df, target_col)

    # Step 2: Train all models
    results = train_all_models(X_train, y_train, X_test, y_test)

    # Step 3: Hyperparameter tuning
    if tune:
        results = tune_top_models(X_train, y_train, results)
        # Re-predict with tuned models
        for name in results:
            results[name]["predictions"] = results[name]["model"].predict(X_test)

    # Step 4: Select best model
    best_name, best_model, best_score = get_best_model(results, X_test, y_test)

    # Step 5: Save best model bundle
    model_path = save_model(best_model, scaler=scaler, encoders=encoders)

    # Package results
    pipeline_results = {
        "results": results,
        "best_model_name": best_name,
        "best_model": best_model,
        "best_score": best_score,
        "model_path": model_path,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": X_train.columns.tolist(),
    }

    return pipeline_results


if __name__ == "__main__":
    from data_loader import load_data, get_approved_data
    from preprocessing import preprocess_pipeline
    from feature_engineering import feature_engineering_pipeline

    df = load_data()
    approved = get_approved_data(df)
    processed, _, _ = preprocess_pipeline(approved)
    engineered = feature_engineering_pipeline(processed, save=False)
    results = training_pipeline(engineered)
