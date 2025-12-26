"""
Linear Regression model for sales forecasting.
"""
import time
import numpy as np
from sklearn.linear_model import LinearRegression
from .base_model import BaseModel

class LinearRegressionModel(BaseModel):
    """Linear Regression model for sales forecasting."""
    
    def __init__(self, model_params=None):
        """
        Initialize the Linear Regression model.
        
        Args:
            model_params (dict, optional): Parameters for the Linear Regression model.
        """
        super().__init__("Linear Regression", model_params)
        self.model = LinearRegression(**self.model_params)
    
    def train(self, X_train, y_train):
        """
        Train the Linear Regression model.
        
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
        Make predictions using the trained Linear Regression model.
        
        Args:
            X: Input features for prediction
            
        Returns:
            numpy.ndarray: Predicted values
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
        return self.model.predict(X)
    
    def get_coefficients(self, feature_names=None):
        """
        Get the model coefficients.
        
        Args:
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature coefficients
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call train() first.")
            
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.model.coef_))]
            
        return pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': self.model.coef_
        }).sort_values('Coefficient', ascending=False)

# Example usage:
if __name__ == "__main__":
    # Sample data for testing
    np.random.seed(42)
    X = np.random.rand(100, 5)
    y = 3 * X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + np.random.normal(0, 0.1, 100)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train model
    model = LinearRegressionModel()
    model.train(X_train, y_train)
    
    # Evaluate model
    metrics = model.evaluate(X_test, y_test)
    
    # Show feature importance
    feature_importance = model.get_coefficients()
    print("\nFeature Coefficients:")
    print(feature_importance)
