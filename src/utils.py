"""
Utility functions for the Hotel Cancellations prediction project.

This module contains helper functions used across the project for
data manipulation, visualization, and evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)


def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', figsize=(8, 6)):
    """
    Plot a confusion matrix with annotations.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    title : str
        Title for the plot
    figsize : tuple
        Figure size (width, height)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The confusion matrix figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    ax.set_xticklabels(['Not Canceled', 'Canceled'])
    ax.set_yticklabels(['Not Canceled', 'Canceled'])
    
    return fig


def plot_roc_curve(y_true, y_pred_proba, model_name='Model', figsize=(8, 6)):
    """
    Plot ROC curve for a binary classifier.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities for the positive class
    model_name : str
        Name of the model for the plot title
    figsize : tuple
        Figure size (width, height)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The ROC curve figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {model_name}')
    ax.legend()
    ax.grid(alpha=0.3)
    
    return fig


def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    Evaluate a trained model and print comprehensive metrics.
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained model
    X_test : array-like
        Test features
    y_test : array-like
        True test labels
    model_name : str
        Name of the model for display
    
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Canceled', 'Canceled']))
    
    return metrics


def plot_feature_importance(model, feature_names, top_n=20, figsize=(10, 8)):
    """
    Plot feature importance for tree-based models.
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    figsize : tuple
        Figure size (width, height)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The feature importance figure
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Model does not have feature_importances_ attribute")
        return None
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(range(top_n), importances[indices])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Top {top_n} Feature Importances')
    ax.invert_yaxis()
    
    return fig


def compare_models(results_dict):
    """
    Create a comparison visualization of multiple models.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and metrics dictionaries as values
    
    Returns:
    --------
    matplotlib.figure.Figure
        The comparison figure
    """
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    
    models = list(results_dict.keys())
    metric_values = {metric: [] for metric in metrics_to_plot}
    
    for model in models:
        for metric in metrics_to_plot:
            if metric in results_dict[model]:
                metric_values[metric].append(results_dict[model][metric])
            else:
                metric_values[metric].append(0)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    width = 0.15
    
    for i, metric in enumerate(metrics_to_plot):
        offset = width * (i - len(metrics_to_plot) / 2)
        ax.bar(x + offset, metric_values[metric], width, label=metric.upper())
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.1])
    
    plt.tight_layout()
    return fig


def load_and_validate_data(filepath):
    """
    Load data from CSV and perform basic validation.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    
    Returns:
    --------
    pandas.DataFrame
        Loaded dataframe
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"\nColumns: {df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(df.head())
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        print("Please ensure the dataset is downloaded and placed in the correct location.")
        return None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
