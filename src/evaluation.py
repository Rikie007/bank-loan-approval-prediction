"""
Evaluation Module
=================
Computes regression metrics, generates comparison tables,
and creates all evaluation visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    mean_absolute_percentage_error
)
from sklearn.model_selection import cross_val_score

from src.data_loader import PLOTS_DIR

# ── Plot Styling ───────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")
FIGSIZE = (12, 8)
DPI = 150


def compute_metrics(y_true, y_pred, model_name="Model"):
    """
    Compute regression metrics for a single model.

    Parameters
    ----------
    y_true : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Name of the model.

    Returns
    -------
    dict
        Dictionary of metric values.
    """
    metrics = {
        "Model": model_name,
        "R² Score": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }
    return metrics


def evaluate_all_models(results, y_test):
    """
    Evaluate all trained models and create a comparison table.

    Parameters
    ----------
    results : dict
        Training results from model_training.train_all_models().
    y_test : pd.Series
        Test target values.

    Returns
    -------
    pd.DataFrame
        Comparison table with metrics for all models.
    """
    print("\n" + "=" * 60)
    print("📊 MODEL EVALUATION")
    print("=" * 60)

    all_metrics = []
    for name, res in results.items():
        y_pred = res["predictions"]
        metrics = compute_metrics(y_test, y_pred, model_name=name)
        metrics["Train Time (s)"] = res.get("train_time", 0)
        all_metrics.append(metrics)

    comparison_df = pd.DataFrame(all_metrics)
    comparison_df = comparison_df.sort_values("R² Score", ascending=False).reset_index(drop=True)

    print("\n📋 Model Comparison Table:")
    print(comparison_df.to_string(index=False))

    # Highlight best
    best_idx = comparison_df["R² Score"].idxmax()
    best_name = comparison_df.loc[best_idx, "Model"]
    best_r2 = comparison_df.loc[best_idx, "R² Score"]
    print(f"\n🏆 Best: {best_name} (R² = {best_r2:.4f})")

    return comparison_df


def plot_model_comparison(comparison_df, save=True):
    """
    Create a bar chart comparing R² scores of all models.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        Model comparison table.
    save : bool
        Whether to save the plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # R² Score comparison
    colors = sns.color_palette("viridis", len(comparison_df))
    bars = axes[0].barh(
        comparison_df["Model"], comparison_df["R² Score"],
        color=colors, edgecolor="white", linewidth=0.5
    )
    axes[0].set_xlabel("R² Score", fontsize=12)
    axes[0].set_title("Model Comparison — R² Score", fontsize=14, fontweight="bold")
    axes[0].set_xlim(0, 1.05)

    # Add value labels
    for bar, val in zip(bars, comparison_df["R² Score"]):
        axes[0].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.4f}", va="center", fontsize=10, fontweight="bold")

    # MAE comparison
    bars2 = axes[1].barh(
        comparison_df["Model"], comparison_df["MAE"],
        color=colors, edgecolor="white", linewidth=0.5
    )
    axes[1].set_xlabel("Mean Absolute Error", fontsize=12)
    axes[1].set_title("Model Comparison — MAE (lower is better)", fontsize=14, fontweight="bold")

    for bar, val in zip(bars2, comparison_df["MAE"]):
        axes[1].text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
                     f"{val:,.0f}", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: model_comparison.png")

    plt.close()


def plot_actual_vs_predicted(y_test, y_pred, model_name="Best Model", save=True):
    """
    Scatter plot of actual vs predicted values.

    Parameters
    ----------
    y_test : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Model name for title.
    save : bool
        Whether to save the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(y_test, y_pred, alpha=0.3, s=15, color="#4ECDC4", edgecolors="none")

    # Perfect prediction line
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")

    ax.set_xlabel("Actual Loan Amount", fontsize=12)
    ax.set_ylabel("Predicted Loan Amount", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.95, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=13, fontweight="bold", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: actual_vs_predicted.png")

    plt.close()


def plot_residuals(y_test, y_pred, model_name="Best Model", save=True):
    """
    Plot residuals (prediction errors) to check for patterns.

    Parameters
    ----------
    y_test : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Model name for title.
    save : bool
        Whether to save the plot.
    """
    residuals = np.array(y_test) - np.array(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=15, color="#FF6B6B", edgecolors="none")
    axes[0].axhline(y=0, color="black", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Values", fontsize=12)
    axes[0].set_ylabel("Residuals", fontsize=12)
    axes[0].set_title(f"Residuals vs Predicted — {model_name}", fontsize=14, fontweight="bold")

    # Residual distribution
    axes[1].hist(residuals, bins=50, color="#C44D58", edgecolor="white", alpha=0.8)
    axes[1].axvline(x=0, color="black", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual Value", fontsize=12)
    axes[1].set_ylabel("Frequency", fontsize=12)
    axes[1].set_title(f"Residual Distribution — {model_name}", fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "residual_analysis.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: residual_analysis.png")

    plt.close()


def plot_feature_importance(model, feature_names, top_n=15, save=True):
    """
    Plot feature importance for tree-based models.

    Parameters
    ----------
    model : object
        Trained model with feature_importances_ attribute.
    feature_names : list
        List of feature names.
    top_n : int
        Number of top features to display.
    save : bool
        Whether to save the plot.
    """
    if not hasattr(model, "feature_importances_"):
        print("⚠️  Model doesn't have feature_importances_ attribute. Skipping.")
        return

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = sns.color_palette("viridis", len(importance_df))
    ax.barh(importance_df["Feature"], importance_df["Importance"],
            color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: feature_importance.png")

    plt.close()

    return importance_df


def plot_cross_validation(results, X_train, y_train, cv=5, save=True):
    """
    Box plot of cross-validation R² scores for all models.

    Parameters
    ----------
    results : dict
        Training results.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    cv : int
        Number of folds.
    save : bool
        Whether to save the plot.
    """
    print(f"\n📊 Computing {cv}-fold cross-validation for all models...")

    cv_scores = {}
    for name, res in results.items():
        scores = cross_val_score(
            res["model"], X_train, y_train,
            cv=cv, scoring="r2", n_jobs=-1
        )
        cv_scores[name] = scores
        print(f"   ↳ {name}: mean R² = {scores.mean():.4f} ± {scores.std():.4f}")

    fig, ax = plt.subplots(figsize=(12, 6))

    data = [scores for scores in cv_scores.values()]
    labels = list(cv_scores.keys())

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)

    colors = sns.color_palette("viridis", len(labels))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("R² Score", fontsize=12)
    ax.set_title(f"{cv}-Fold Cross-Validation Scores", fontsize=14, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "cross_validation.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: cross_validation.png")

    plt.close()

    return cv_scores


def plot_prediction_error_dist(y_test, y_pred, model_name="Best Model", save=True):
    """
    Plot the distribution of prediction errors as percentage.

    Parameters
    ----------
    y_test : array-like
        Actual values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Model name for title.
    save : bool
        Whether to save the plot.
    """
    pct_error = np.abs((np.array(y_test) - np.array(y_pred)) / (np.array(y_test) + 1)) * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(pct_error, bins=50, color="#556270", edgecolor="white", alpha=0.8)
    ax.axvline(x=np.median(pct_error), color="red", linestyle="--",
               linewidth=2, label=f"Median: {np.median(pct_error):.1f}%")
    ax.set_xlabel("Absolute Percentage Error (%)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(f"Prediction Error Distribution — {model_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    plt.tight_layout()

    if save:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, "prediction_error_dist.png"),
                    dpi=DPI, bbox_inches="tight")
        print("📊 Saved: prediction_error_dist.png")

    plt.close()


def evaluation_pipeline(pipeline_results, save_plots=True):
    """
    Run the complete evaluation pipeline.

    Parameters
    ----------
    pipeline_results : dict
        Results from model_training.training_pipeline().
    save_plots : bool
        Whether to save all plots.

    Returns
    -------
    pd.DataFrame
        Model comparison table.
    """
    print("\n" + "=" * 60)
    print("📊 EVALUATION PIPELINE")
    print("=" * 60)

    results = pipeline_results["results"]
    X_train = pipeline_results["X_train"]
    X_test = pipeline_results["X_test"]
    y_train = pipeline_results["y_train"]
    y_test = pipeline_results["y_test"]
    best_name = pipeline_results["best_model_name"]
    best_model = pipeline_results["best_model"]
    feature_names = pipeline_results["feature_names"]

    # 1. Comparison table
    comparison_df = evaluate_all_models(results, y_test)

    # 2. Model comparison bar chart
    plot_model_comparison(comparison_df, save=save_plots)

    # 3. Actual vs Predicted (best model)
    best_pred = best_model.predict(X_test)
    plot_actual_vs_predicted(y_test, best_pred, model_name=best_name, save=save_plots)

    # 4. Residual analysis (best model)
    plot_residuals(y_test, best_pred, model_name=best_name, save=save_plots)

    # 5. Feature importance (best model)
    plot_feature_importance(best_model, feature_names, save=save_plots)

    # 6. Cross-validation
    cv_scores = plot_cross_validation(results, X_train, y_train, save=save_plots)

    # 7. Prediction error distribution
    plot_prediction_error_dist(y_test, best_pred, model_name=best_name, save=save_plots)

    # Save comparison table
    os.makedirs(PLOTS_DIR, exist_ok=True)
    comparison_df.to_csv(os.path.join(PLOTS_DIR, "model_comparison.csv"), index=False)
    print(f"\n💾 Saved comparison table to: {os.path.join(PLOTS_DIR, 'model_comparison.csv')}")

    print(f"\n✅ Evaluation complete! All plots saved to: {PLOTS_DIR}/")
    return comparison_df


if __name__ == "__main__":
    print("Run this module through main.py for the full pipeline.")
