"""
Model training and evaluation module for Hotel Cancellations prediction.

This module contains functions for training multiple classification models,
evaluating their performance, and selecting the best model.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")


class ModelTrainer:
    """
    Train and evaluate multiple classification models for hotel cancellation prediction.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize ModelTrainer with default hyperparameters.
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.results = {}
        
        # Initialize models with default hyperparameters
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize different classification models."""
        
        # Logistic Regression (baseline)
        self.models['Logistic Regression'] = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000
        )
        
        # Random Forest
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # Gradient Boosting
        self.models['Gradient Boosting'] = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=self.random_state
        )
        
        # XGBoost (if available)
        if XGBOOST_AVAILABLE:
            self.models['XGBoost'] = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=self.random_state,
                eval_metric='logloss'
            )
        
        # Support Vector Machine (for smaller datasets)
        # Note: SVM can be slow on large datasets
        # Uncomment if you want to include it
        # self.models['SVM'] = SVC(
        #     kernel='rbf',
        #     probability=True,
        #     random_state=self.random_state
        # )
    
    def train_all_models(self, X_train, y_train, verbose=True):
        """
        Train all initialized models.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        dict
            Dictionary of trained models
        """
        for name, model in self.models.items():
            if verbose:
                print(f"Training {name}...")
            
            try:
                model.fit(X_train, y_train)
                self.trained_models[name] = model
                
                if verbose:
                    print(f"✓ {name} trained successfully")
            except Exception as e:
                if verbose:
                    print(f"✗ Error training {name}: {e}")
        
        return self.trained_models
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models.
        
        Parameters:
        -----------
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame containing evaluation metrics for all models
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score
        )
        
        results = []
        
        for name, model in self.trained_models.items():
            try:
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                
                metrics = {
                    'Model': name,
                    'Accuracy': accuracy_score(y_test, y_pred),
                    'Precision': precision_score(y_test, y_pred),
                    'Recall': recall_score(y_test, y_pred),
                    'F1-Score': f1_score(y_test, y_pred),
                }
                
                if y_pred_proba is not None:
                    metrics['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
                
                results.append(metrics)
                self.results[name] = metrics
                
            except Exception as e:
                print(f"Error evaluating {name}: {e}")
        
        results_df = pd.DataFrame(results)
        return results_df
    
    def cross_validate_model(self, model_name, X, y, cv=5):
        """
        Perform cross-validation on a specific model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to cross-validate
        X : array-like
            Features
        y : array-like
            Labels
        cv : int
            Number of cross-validation folds
            
        Returns:
        --------
        dict
            Dictionary containing cross-validation scores
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found")
            return None
        
        model = self.models[model_name]
        
        cv_scores = {
            'accuracy': cross_val_score(model, X, y, cv=cv, scoring='accuracy'),
            'precision': cross_val_score(model, X, y, cv=cv, scoring='precision'),
            'recall': cross_val_score(model, X, y, cv=cv, scoring='recall'),
            'f1': cross_val_score(model, X, y, cv=cv, scoring='f1'),
            'roc_auc': cross_val_score(model, X, y, cv=cv, scoring='roc_auc'),
        }
        
        print(f"\nCross-Validation Results for {model_name} ({cv}-fold):")
        print("="*60)
        for metric, scores in cv_scores.items():
            print(f"{metric.upper():12s}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return cv_scores
    
    def get_best_model(self, metric='f1_score'):
        """
        Get the best performing model based on a specific metric.
        
        Parameters:
        -----------
        metric : str
            Metric to use for selection ('accuracy', 'precision', 'recall', 'f1_score', 'roc_auc')
            
        Returns:
        --------
        tuple
            (model_name, trained_model, score)
        """
        if not self.results:
            print("No results available. Run evaluate_models first.")
            return None
        
        metric_map = {
            'accuracy': 'Accuracy',
            'precision': 'Precision',
            'recall': 'Recall',
            'f1_score': 'F1-Score',
            'roc_auc': 'ROC-AUC'
        }
        
        metric_key = metric_map.get(metric, 'F1-Score')
        
        best_model_name = None
        best_score = -1
        
        for name, metrics in self.results.items():
            if metric_key in metrics and metrics[metric_key] > best_score:
                best_score = metrics[metric_key]
                best_model_name = name
        
        if best_model_name:
            print(f"\nBest Model (based on {metric_key}): {best_model_name}")
            print(f"Score: {best_score:.4f}")
            return best_model_name, self.trained_models[best_model_name], best_score
        
        return None
    
    def predict(self, model_name, X):
        """
        Make predictions using a specific trained model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to use
        X : array-like
            Features to predict
            
        Returns:
        --------
        array-like
            Predictions
        """
        if model_name not in self.trained_models:
            print(f"Model {model_name} not trained yet")
            return None
        
        return self.trained_models[model_name].predict(X)
    
    def predict_proba(self, model_name, X):
        """
        Get prediction probabilities using a specific trained model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to use
        X : array-like
            Features to predict
            
        Returns:
        --------
        array-like
            Prediction probabilities
        """
        if model_name not in self.trained_models:
            print(f"Model {model_name} not trained yet")
            return None
        
        model = self.trained_models[model_name]
        if not hasattr(model, 'predict_proba'):
            print(f"Model {model_name} does not support probability predictions")
            return None
        
        return model.predict_proba(X)


def select_model_for_business(results_df, business_priority='balanced'):
    """
    Select the best model based on business priorities.
    
    Parameters:
    -----------
    results_df : pandas.DataFrame
        DataFrame with model evaluation results
    business_priority : str
        Business priority: 'balanced', 'minimize_false_negatives', 'minimize_false_positives'
        
    Returns:
    --------
    str
        Name of the recommended model
    """
    if business_priority == 'minimize_false_negatives':
        # Prioritize recall (catch all actual cancellations)
        best_model = results_df.loc[results_df['Recall'].idxmax(), 'Model']
        print(f"\nBusiness Priority: Minimize False Negatives (High Recall)")
        print(f"Recommended Model: {best_model}")
        
    elif business_priority == 'minimize_false_positives':
        # Prioritize precision (avoid false alarms)
        best_model = results_df.loc[results_df['Precision'].idxmax(), 'Model']
        print(f"\nBusiness Priority: Minimize False Positives (High Precision)")
        print(f"Recommended Model: {best_model}")
        
    else:  # balanced
        # Prioritize F1-Score (balance between precision and recall)
        best_model = results_df.loc[results_df['F1-Score'].idxmax(), 'Model']
        print(f"\nBusiness Priority: Balanced Performance (High F1-Score)")
        print(f"Recommended Model: {best_model}")
    
    return best_model
