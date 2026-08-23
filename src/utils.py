"""
Utility functions for visualization and analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import config
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Creates histograms showing the distribution of all numerical columns
def plot_data_distribution(df, save_path=None):
    """
    Plot distribution of all numerical columns
    """
    plt.style.use(config.VIZ_STYLE)
    
    n_cols = len(df.columns) # Number of columns in DataFrame
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, n_rows * 4))  # 3=col and 15 width, height adjust
    axes = axes.flatten()   # Flattens 2D array of axes into 1D array
    
    for idx, col in enumerate(df.columns):
        sns.histplot(df[col], kde=True, ax=axes[idx], color=config.VIZ_COLORS[idx % len(config.VIZ_COLORS)])
        axes[idx].set_title(f'Distribution of {col}')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
    
    # Hide empty subplots 
    for idx in range(len(df.columns), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()

    #Saves the plot if a path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight') #api=300 High resolution, tigth=remove extra whitespace
        logger.info(f"✅ Plot saved to {save_path}")
    
    plt.show()

def plot_scatter_matrix(df, features, target, save_path=None):
    """
    Create scatter plot matrix to visualize relationships
    """
    plt.style.use(config.VIZ_STYLE)
    
    # Select features and target
    plot_data = df[features + [target]]
    
    # Create pairplot
    g = sns.pairplot(plot_data, 
                     diag_kind='kde',
                     plot_kws={'alpha': 0.6, 's': 50},
                     diag_kws={'color': config.VIZ_COLORS[0]})
    
    plt.suptitle('Relationship between Features and Target', y=1.02)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Pairplot saved to {save_path}")
    
    plt.show()

def plot_correlation_heatmap(df, save_path=None):
    """
    Plot correlation heatmap
    """
    plt.style.use(config.VIZ_STYLE)
    
    plt.figure(figsize=(10, 8))
    correlation = df.corr()
    
    mask = np.triu(np.ones_like(correlation, dtype=bool))
    
    sns.heatmap(correlation, 
                mask=mask,
                annot=True, 
                fmt='.2f',
                cmap='coolwarm',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Heatmap of Features', fontsize=16, pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Heatmap saved to {save_path}")
    
    plt.show()

def plot_model_comparison(results_dict, save_path=None):
    """
    Plot comparison of different models
    """
    plt.style.use(config.VIZ_STYLE)
    
    models = list(results_dict.keys())
    r2_scores = [results_dict[m]['test_r2'] for m in models]
    rmse_scores = [results_dict[m]['test_rmse'] for m in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # R² Scores
    bars1 = ax1.bar(models, r2_scores, color=config.VIZ_COLORS[:len(models)])
    ax1.set_title('R² Scores by Model', fontsize=14, pad=15)
    ax1.set_xlabel('Model')
    ax1.set_ylabel('R² Score')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars1, r2_scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=10)
    
    # RMSE Scores
    bars2 = ax2.bar(models, rmse_scores, color=config.VIZ_COLORS[:len(models)])
    ax2.set_title('RMSE Scores by Model', fontsize=14, pad=15)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('RMSE Score')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars2, rmse_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{score:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Comparison plot saved to {save_path}")
    
    plt.show()

def plot_prediction_vs_actual(y_test, y_pred, model_name, save_path=None):
    """
    Plot predicted vs actual values
    """
    plt.style.use(config.VIZ_STYLE)
    
    plt.figure(figsize=(8, 8))
    
    plt.scatter(y_test, y_pred, alpha=0.6, color=config.VIZ_COLORS[0])
    
    # Add perfect prediction line
    min_val = min(min(y_test), min(y_pred))
    max_val = max(max(y_test), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 
             'r--', alpha=0.8, label='Perfect Prediction')
    
    plt.xlabel('Actual Marks', fontsize=12)
    plt.ylabel('Predicted Marks', fontsize=12)
    plt.title(f'Predicted vs Actual Marks - {model_name}', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    text = f'R² = {r2:.4f}\nMAE = {mae:.2f}'
    plt.text(0.05, 0.95, text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Plot saved to {save_path}")
    
    plt.show()

def plot_feature_importance(feature_importance_df, save_path=None):
    """
    Plot feature importance
    """
    plt.style.use(config.VIZ_STYLE)
    
    plt.figure(figsize=(10, 6))
    
    # Sort by importance
    feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)
    
    sns.barplot(data=feature_importance_df, 
                x='Importance', 
                y='Feature',
                palette=config.VIZ_COLORS[:len(feature_importance_df)])
    
    plt.title('Feature Importance', fontsize=16, pad=20)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for idx, row in feature_importance_df.iterrows():
        plt.text(row['Importance'] + 0.01, idx, 
                f'{row["Importance"]:.4f}', 
                va='center', fontsize=10)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Feature importance plot saved to {save_path}")
    
    plt.show()

def create_all_visualizations(df, results_dict, y_test, y_pred, model_name):
    """
    Create all visualizations at once
    """
    # Create output directory for plots
    plots_dir = Path('plots')
    plots_dir.mkdir(exist_ok=True)
    
    # Plot 1: Data distributions
    plot_data_distribution(df, save_path=plots_dir / 'data_distribution.png')
    
    # Plot 2: Correlation heatmap
    plot_correlation_heatmap(df, save_path=plots_dir / 'correlation_heatmap.png')
    
    # Plot 3: Model comparison
    plot_model_comparison(results_dict, save_path=plots_dir / 'model_comparison.png')
    
    # Plot 4: Predictions vs actual
    plot_prediction_vs_actual(y_test, y_pred, model_name, 
                            save_path=plots_dir / 'predictions_vs_actual.png')