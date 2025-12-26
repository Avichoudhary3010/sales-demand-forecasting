"""
Data preprocessing module for the Sales Demand Forecasting system.
Handles data loading, cleaning, feature engineering, and preparation for modeling.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, data_path=None, target_column='Sales_Quantity'):
        """
        Initialize the DataPreprocessor.
        
        Args:
            data_path (str, optional): Path to the CSV file containing sales data.
            target_column (str): Name of the target variable column.
        """
        self.data = None
        self.target_column = target_column
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(handle_unknown='ignore')
        self.label_encoders = {}
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path):
        """Load data from a CSV file."""
        self.data = pd.read_csv(data_path)
        print(f"Loaded data with shape: {self.data.shape}")
    
    def preprocess(self, test_size=0.2, random_state=42):
        """
        Preprocess the data for modeling.
        
        Args:
            test_size (float): Proportion of data to use for testing.
            random_state (int): Random seed for reproducibility.
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Make a copy to avoid modifying the original data
        df = self.data.copy()
        
        # 1. Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        # 2. Extract date features
        self._extract_date_features(df)
        
        # 3. Handle missing values
        self._handle_missing_values(df)
        
        # 4. Handle outliers
        self._handle_outliers(df)
        
        # 5. Encode categorical variables
        self._encode_categoricals(df)
        
        # 6. Prepare features and target
        X = df.drop(columns=[self.target_column, 'Date'])
        y = df[self.target_column]
        
        # 7. Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        # 8. Scale numerical features
        self._scale_features(X_train, X_test)
        
        return X_train, X_test, y_train, y_test
    
    def _extract_date_features(self, df):
        """Extract features from the date column."""
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df['Week'] = df['Date'].dt.isocalendar().week
        df['Weekday'] = df['Date'].dt.weekday
        df['DayOfYear'] = df['Date'].dt.dayofyear
        df['Quarter'] = df['Date'].dt.quarter
        df['IsWeekend'] = df['Weekday'].isin([5, 6]).astype(int)
        
        # Cyclical encoding for periodic features
        for col in ['Month', 'Day', 'Weekday', 'Week', 'DayOfYear']:
            max_val = df[col].max()
            df[f'{col}_sin'] = np.sin(2 * np.pi * df[col] / max_val)
            df[f'{col}_cos'] = np.cos(2 * np.pi * df[col] / max_val)
    
    def _handle_missing_values(self, df):
        """Handle missing values in the dataset."""
        # Fill missing numerical values with median
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns
        for col in num_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill missing categorical values with mode
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
    
    def _handle_outliers(self, df):
        """Handle outliers in numerical columns."""
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns
        
        for col in num_cols:
            if col == self.target_column:
                # Use IQR method for target variable
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap the outliers
                df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
                df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    
    def _encode_categoricals(self, df):
        """Encode categorical variables."""
        # Binary encoding for Yes/No columns
        binary_cols = ['Promotion', 'Holiday']
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].map({'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, True: 1, False: 0})
                df[col] = df[col].astype(int)
        
        # Label encoding for other categorical variables
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if col not in binary_cols and col != 'Date':
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
    
    def _scale_features(self, X_train, X_test):
        """Scale numerical features."""
        # Get numerical columns (excluding binary and target)
        num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
        binary_cols = ['Promotion', 'Holiday']
        num_cols = [col for col in num_cols if col not in binary_cols]
        
        if len(num_cols) > 0:
            # Fit on training data
            self.scaler.fit(X_train[num_cols])
            
            # Transform both training and test data
            X_train[num_cols] = self.scaler.transform(X_train[num_cols])
            X_test[num_cols] = self.scaler.transform(X_test[num_cols])
            
            # Convert back to DataFrame to preserve column names
            X_train = pd.DataFrame(X_train, columns=X_train.columns)
            X_test = pd.DataFrame(X_test, columns=X_test.columns)
    
    def prepare_future_data(self, future_dates):
        """
        Prepare future data for forecasting.
        
        Args:
            future_dates (list or pd.DatetimeIndex): List of future dates to forecast.
            
        Returns:
            pd.DataFrame: Preprocessed future data
        """
        future_df = pd.DataFrame({'Date': future_dates})
        future_df['Date'] = pd.to_datetime(future_df['Date'])
        
        # Extract date features
        self._extract_date_features(future_df)
        
        # Add other required columns with default values
        for col in self.data.columns:
            if col not in future_df.columns and col != 'Date' and col != self.target_column:
                if col in ['Promotion', 'Holiday']:
                    future_df[col] = 0  # Default to no promotion/holiday
                else:
                    # For other columns, use the most common value
                    if col in self.data.columns:
                        future_df[col] = self.data[col].mode()[0]
        
        # Reorder columns to match training data
        future_df = future_df[self.data.drop(columns=[self.target_column]).columns]
        
        # Apply the same preprocessing as training data
        self._handle_missing_values(future_df)
        self._encode_categoricals(future_df)
        
        # Scale numerical features
        num_cols = future_df.select_dtypes(include=['int64', 'float64']).columns
        binary_cols = ['Promotion', 'Holiday']
        num_cols = [col for col in num_cols if col not in binary_cols]
        
        if len(num_cols) > 0:
            future_df[num_cols] = self.scaler.transform(future_df[num_cols])
        
        return future_df
