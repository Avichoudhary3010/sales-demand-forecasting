"""
XGBoost model for sales forecasting.
"""
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from .base_model import BaseModel

class XGBoostModel(BaseModel):
    """XGBoost model for sales forecasting."""
    
    def __init__(self, model_params=None):
        """
        Initialize the XGBoost model.
        
        Args:
            model_params (dict, optional): Parameters for the XGBoost model.
                Defaults to {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42,
                    'n_jobs': -1
                }
        """
        default_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'objective': 'reg:squarederror',  # Standard objective for regression
            'eval_metric': 'rmse'  # Default evaluation metric
        }
        
        # Update default params with any user-provided params
        if model_params:
            default_params.update(model_params)
            
        super().__init__("XGBoost", default_params)
        self.model = xgb.XGBRegressor(**self.model_params)
        self.evals_result_ = None
    
    def train(self, X_train, y_train, X_val=None, y_val=None, early_stopping_rounds=10, verbose_eval=50):
        """
        Train the XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training target values
            X_val: Validation features (optional, used for early stopping)
            y_val: Validation target values (optional, used for early stopping)
            early_stopping_rounds: Number of rounds to wait before early stopping
            verbose_eval: Print evaluation metrics every N rounds (0 to disable)
        """
        start_time = time.time()
        
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            
            self.model = xgb.XGBRegressor(**self.model_params)
            
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                verbose=bool(verbose_eval)
            )
            
            # Store evaluation results
            self.evals_result_ = self.model.evals_result()
        else:
            self.model.fit(X_train, y_train)
        
        self.training_time = time.time() - start_time
        self.is_trained = True
        print(f"{self.model_name} trained in {self.training_time:.2f} seconds")
    
    def predict(self, X):
        """
        Make predictions using the trained XGBoost model.
        
        Args:
            X: Input features for prediction
            
        Returns:
            numpy.ndarray: Predicted values
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
        return self.model.predict(X)
    
    def plot_learning_curves(self):
        """Plot learning curves if validation data was used during training."""
        if self.evals_result_ is None:
            print("No evaluation results available. Make sure to provide validation data during training.")
            return
            
        results = self.evals_result_
        epochs = len(results['validation_0']['rmse'])
        x_axis = range(0, epochs)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot training and validation error
        ax.plot(x_axis, results['validation_0']['rmse'], label='Train')
        ax.plot(x_axis, results['validation_1']['rmse'], label='Validation')
        
        ax.legend()
        plt.ylabel('RMSE')
        plt.title('XGBoost Learning Curves')
        plt.show()
    
    def get_feature_importance(self, feature_names=None, importance_type='weight'):
        """
        Get feature importances from the trained model.
        
        Args:
            feature_names: List of feature names
            importance_type: Type of importance to calculate. Options:
                - 'weight': Number of times a feature appears in a tree
                - 'gain': Average gain of splits which use the feature
                - 'cover': Average coverage of splits which use the feature
                - 'total_gain': Total gain across all splits using the feature
                - 'total_cover': Total coverage across all splits using the feature
                
        Returns:
            DataFrame with feature importances
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
            
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(self.model.n_features_in_)]
            
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Convert to DataFrame and ensure all features are included
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': [importance.get(f'f{i}', 0) for i in range(len(feature_names))]
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    
    def tune_hyperparameters(self, X_train, y_train, X_val=None, y_val=None, param_grid=None, cv=3):
        """
        Perform hyperparameter tuning using GridSearchCV or custom validation.
        
        Args:
            X_train: Training features
            y_train: Training target values
            X_val: Validation features (optional, used if cv is None)
            y_val: Validation target values (optional, used if cv is None)
            param_grid: Parameter grid for tuning
            cv: Number of cross-validation folds or None to use validation set
            
        Returns:
            dict: Best parameters found
        """
        if param_grid is None:
            param_grid = {
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'n_estimators': [100, 200],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'min_child_weight': [1, 3, 5]
            }
        
        if cv is not None:
            # Use GridSearchCV for cross-validation
            from sklearn.model_selection import GridSearchCV
            
            grid_search = GridSearchCV(
                estimator=xgb.XGBRegressor(
                    random_state=self.model_params.get('random_state', 42),
                    n_jobs=self.model_params.get('n_jobs', -1),
                    objective='reg:squarederror'
                ),
                param_grid=param_grid,
                cv=cv,
                scoring='neg_mean_squared_error',
                n_jobs=1,  # Avoid nested parallelism
                verbose=2
            )
            
            print("Performing hyperparameter tuning with cross-validation...")
            grid_search.fit(X_train, y_train)
            
            best_params = grid_search.best_params_
            best_score = -grid_search.best_score_
            
        else:
            # Custom validation approach
            if X_val is None or y_val is None:
                raise ValueError("X_val and y_val must be provided when cv is None")
                
            best_score = float('inf')
            best_params = {}
            
            # Simple grid search with validation set
            from itertools import product
            
            # Generate all parameter combinations
            keys, values = zip(*param_grid.items())
            param_combinations = [dict(zip(keys, v)) for v in product(*values)]
            
            print(f"Performing hyperparameter tuning with validation set ({len(param_combinations)} combinations)...")
            
            for i, params in enumerate(param_combinations, 1):
                print(f"\nTesting combination {i}/{len(param_combinations)}: {params}")
                
                # Update model with current parameters
                current_params = self.model_params.copy()
                current_params.update(params)
                
                # Train model with current parameters
                model = xgb.XGBRegressor(**current_params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_train, y_train), (X_val, y_val)],
                    early_stopping_rounds=10,
                    verbose=False
                )
                
                # Get validation score
                val_score = model.evals_result()['validation_1']['rmse'][-1]
                print(f"Validation RMSE: {val_score:.4f}")
                
                # Update best parameters if needed
                if val_score < best_score:
                    best_score = val_score
                    best_params = params
                    print("New best parameters found!")
        
        # Update model with best parameters
        self.model_params.update(best_params)
        self.model = xgb.XGBRegressor(**self.model_params)
        
        print(f"\nBest parameters: {best_params}")
        print(f"Best {'CV' if cv is not None else 'validation'} score: {best_score:.4f}")
        
        return best_params

# Example usage:
if __name__ == "__main__":
    # Sample data for testing
    np.random.seed(42)
    X = np.random.rand(1000, 5)
    y = 3 * X[:, 0] + 2 * X[:, 1] ** 2 - 1.5 * X[:, 2] * X[:, 3] + np.random.normal(0, 0.1, 1000)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42)
    
    # Create and train model
    model = XGBoostModel({
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': 42
    })
    
    # Option 1: Train with validation set for early stopping
    model.train(X_train, y_train, X_val, y_val, early_stopping_rounds=10, verbose_eval=10)
    
    # Option 2: Perform hyperparameter tuning
    # best_params = model.tune_hyperparameters(X_train, y_train, X_val, y_val, cv=None)
    # model.train(X_train, y_train, X_val, y_val)  # Retrain with best params
    
    # Evaluate model
    metrics = model.evaluate(X_test, y_test)
    
    # Show feature importance
    feature_importance = model.get_feature_importance(importance_type='gain')
    print("\nFeature Importances (Gain):")
    print(feature_importance.head(10))
    
    # Plot learning curves
    model.plot_learning_curves()
    
    # Plot feature importance
    model.plot_feature_importance([f"feature_{i}" for i in range(X.shape[1])])
