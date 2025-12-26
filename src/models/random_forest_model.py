"""
Random Forest model for sales forecasting.
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .base_model import BaseModel

class RandomForestModel(BaseModel):
    """Random Forest model for sales forecasting."""
    
    def __init__(self, model_params=None):
        """
        Initialize the Random Forest model.
        
        Args:
            model_params (dict, optional): Parameters for the Random Forest model.
                Defaults to {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'random_state': 42,
                    'n_jobs': -1
                }
        """
        default_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42,
            'n_jobs': -1  # Use all available cores
        }
        
        # Update default params with any user-provided params
        if model_params:
            default_params.update(model_params)
            
        super().__init__("Random Forest", default_params)
        self.model = RandomForestRegressor(**self.model_params)
    
    def train(self, X_train, y_train):
        """
        Train the Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training target values
        """
        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time
        self.is_trained = True
        print(f"{self.model_name} trained in {self.training_time:.2f} seconds")
    
    def predict(self, X):
        """
        Make predictions using the trained Random Forest model.
        
        Args:
            X: Input features for prediction
            
        Returns:
            numpy.ndarray: Predicted values
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
        return self.model.predict(X)
    
    def get_feature_importance(self, feature_names=None):
        """
        Get feature importances from the trained model.
        
        Args:
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importances
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
            
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.model.feature_importances_))]
            
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
    
    def tune_hyperparameters(self, X_train, y_train, param_grid=None, cv=5):
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training target values
            param_grid: Parameter grid for GridSearchCV
            cv: Number of cross-validation folds
            
        Returns:
            dict: Best parameters found
        """
        from sklearn.model_selection import GridSearchCV
        
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        
        grid_search = GridSearchCV(
            estimator=RandomForestRegressor(
                random_state=self.model_params.get('random_state', 42),
                n_jobs=self.model_params.get('n_jobs', -1)
            ),
            param_grid=param_grid,
            cv=cv,
            scoring='neg_mean_squared_error',
            n_jobs=1  # Avoid nested parallelism
        )
        
        print("Performing hyperparameter tuning...")
        grid_search.fit(X_train, y_train)
        
        # Update model with best parameters
        self.model_params.update(grid_search.best_params_)
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {-grid_search.best_score_:.4f}")
        
        return grid_search.best_params_

# Example usage:
if __name__ == "__main__":
    # Sample data for testing
    np.random.seed(42)
    X = np.random.rand(1000, 5)
    y = 3 * X[:, 0] + 2 * X[:, 1] ** 2 - 1.5 * X[:, 2] * X[:, 3] + np.random.normal(0, 0.1, 1000)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train model
    model = RandomForestModel({
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42
    })
    
    # Optionally perform hyperparameter tuning
    # best_params = model.tune_hyperparameters(X_train, y_train)
    
    # Train the model
    model.train(X_train, y_train)
    
    # Evaluate model
    metrics = model.evaluate(X_test, y_test)
    
    # Show feature importance
    feature_importance = model.get_feature_importance([f"feature_{i}" for i in range(X.shape[1])])
    print("\nFeature Importances:")
    print(feature_importance)
    
    # Plot feature importance
    model.plot_feature_importance([f"feature_{i}" for i in range(X.shape[1])])
