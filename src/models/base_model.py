"""
Base model class for all forecasting models.
"""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib
import os

class BaseModel(ABC):
    """Abstract base class for all forecasting models."""
    
    def __init__(self, model_name, model_params=None):
        """
        Initialize the base model.
        
        Args:
            model_name (str): Name of the model.
            model_params (dict, optional): Parameters for the model.
        """
        self.model_name = model_name
        self.model = None
        self.model_params = model_params or {}
        self.is_trained = False
        self.training_time = None
        self.metrics = {}
    
    @abstractmethod
    def train(self, X_train, y_train):
        """Train the model on the given data."""
        pass
    
    @abstractmethod
    def predict(self, X):
        """Make predictions using the trained model."""
        pass
    
    def evaluate(self, X_test, y_test, verbose=True):
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: True target values
            verbose: Whether to print evaluation metrics
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
            
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_test - y_pred) / np.maximum(1, y_test))) * 100  # Avoid division by zero
        
        self.metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape
        }
        
        if verbose:
            print(f"\n{self.model_name} Evaluation Metrics:")
            print(f"MAE: {mae:.4f}")
            print(f"MSE: {mse:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"MAPE: {mape:.2f}%")
        
        return self.metrics
    
    def plot_predictions(self, y_true, y_pred, title_suffix=""):
        """
        Plot actual vs predicted values.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            title_suffix: Optional suffix for the plot title
        """
        plt.figure(figsize=(12, 6))
        plt.plot(y_true.values, label='Actual', alpha=0.7)
        plt.plot(y_pred, label='Predicted', alpha=0.7)
        plt.title(f"{self.model_name} - Actual vs Predicted {title_suffix}".strip())
        plt.xlabel('Time')
        plt.ylabel('Sales Quantity')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def save_model(self, directory='saved_models'):
        """
        Save the trained model to disk.
        
        Args:
            directory (str): Directory to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save an untrained model.")
            
        os.makedirs(directory, exist_ok=True)
        model_path = os.path.join(directory, f"{self.model_name.lower().replace(' ', '_')}.pkl")
        joblib.dump(self, model_path)
        print(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path):
        """
        Load a saved model from disk.
        
        Args:
            model_path (str): Path to the saved model
            
        Returns:
            BaseModel: Loaded model instance
        """
        return joblib.load(model_path)
    
    def feature_importance(self, feature_names=None):
        """
        Get feature importances if the model supports it.
        
        Args:
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importances if available, None otherwise
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(len(importances))]
            return pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
        return None
    
    def plot_feature_importance(self, feature_names=None, top_n=10):
        """
        Plot feature importances if the model supports it.
        
        Args:
            feature_names: List of feature names
            top_n: Number of top features to show
        """
        importance_df = self.feature_importance(feature_names)
        if importance_df is not None:
            plt.figure(figsize=(10, 6))
            importance_df.head(top_n).sort_values('Importance', ascending=True).plot(
                x='Feature', y='Importance', kind='barh', legend=False
            )
            plt.title(f"{self.model_name} - Top {top_n} Feature Importances")
            plt.xlabel('Importance Score')
            plt.tight_layout()
            plt.show()
        else:
            print("Feature importance not available for this model.")
