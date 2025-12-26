"""
Sales Demand Forecasting - Streamlit App
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Sales Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📊 Sales Demand Forecasting")
st.markdown("---")

# Sidebar
st.sidebar.header("Settings")

# File upload
st.sidebar.subheader("1. Upload Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload your sales data (CSV)", 
    type=["csv"],
    help="Upload a CSV file with columns: Date, Product_ID, Store, Sales_Quantity, Price, Promotion, Holiday"
)

# Sample data
@st.cache_data
def load_sample_data():
    """Generate sample sales data"""
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    n = len(dates)
    
    data = {
        'Date': dates,
        'Product_ID': ['PROD_' + str(i%5 + 1) for i in range(n)],
        'Store': ['STORE_' + str(i%3 + 1) for i in range(n)],
        'Sales_Quantity': [max(0, int(100 + 50 * (i%30)/30 + 20 * (i%7)/7 + 10 * (i%365)/365 + 5 * (i%90)/90 + 2 * (i%14)/14 + 0.1 * i + 5 * (i%30==0) + 10 * (i%7==0) + np.random.normal(0, 5))) for i in range(n)],
        'Price': [10.0 + (i%10) * 0.5 for i in range(n)],
        'Promotion': [(i%7 == 0) or (i%30 == 0) for i in range(n)],
        'Holiday': [(i%30 == 0) or (i%90 == 0) for i in range(n)]
    }
    return pd.DataFrame(data)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
    st.session_state.processed = False

# Load data
if uploaded_file is not None:
    try:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.session_state.df['Date'] = pd.to_datetime(st.session_state.df['Date'])
        st.sidebar.success("Data loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {str(e)}")
else:
    if st.sidebar.button("Load Sample Data"):
        st.session_state.df = load_sample_data()
        st.sidebar.success("Sample data loaded!")

# Main content
if st.session_state.df is not None:
    st.subheader("Data Preview")
    st.dataframe(st.session_state.df.head(), use_container_width=True)
    
    # Basic statistics
    st.subheader("Basic Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(st.session_state.df))
    with col2:
        st.metric("Date Range", 
                 f"{st.session_state.df['Date'].min().strftime('%Y-%m-%d')} to {st.session_state.df['Date'].max().strftime('%Y-%m-%d')}")
    with col3:
        st.metric("Unique Products", st.session_state.df['Product_ID'].nunique())
    
    # Data visualization
    st.subheader("Sales Over Time")
    
    # Aggregate data by date
    sales_by_date = st.session_state.df.groupby('Date')['Sales_Quantity'].sum().reset_index()
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.lineplot(data=sales_by_date, x='Date', y='Sales_Quantity', ax=ax)
    plt.title("Daily Sales Trend")
    plt.xticks(rotation=45)
    st.pyplot(fig)
    
    # Model selection
    st.sidebar.subheader("2. Model Settings")
    model_type = st.sidebar.selectbox(
        "Select Model",
        ["Linear Regression", "Random Forest", "XGBoost", "ARIMA"]
    )
    
    # Forecast period
    forecast_days = st.sidebar.slider(
        "Forecast Period (days)",
        min_value=7,
        max_value=90,
        value=30,
        step=7
    )
    
    # Train model button
    if st.sidebar.button("Train Model"):
        with st.spinner(f"Training {model_type} model..."):
            # Here you would add your actual model training code
            # For now, we'll just simulate training
            import time
            time.sleep(2)
            st.session_state.processed = True
            st.sidebar.success("Model trained successfully!")
    
    if st.session_state.processed:
        st.subheader(f"{model_type} Forecast")
        st.warning("⚠️ Model training is not fully implemented yet. This is a placeholder.")
        
        # Generate some dummy forecast data
        last_date = st.session_state.df['Date'].max()
        future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_days + 1)]
        forecast_data = {
            'Date': future_dates,
            'Forecast': [st.session_state.df['Sales_Quantity'].mean() * (1 + 0.05 * i/forecast_days) for i in range(forecast_days)]
        }
        forecast_df = pd.DataFrame(forecast_data)
        
        # Plot forecast
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.lineplot(data=sales_by_date, x='Date', y='Sales_Quantity', label='Historical', ax=ax)
        sns.lineplot(data=forecast_df, x='Date', y='Forecast', label='Forecast', color='red', ax=ax)
        plt.title(f"Sales Forecast - Next {forecast_days} Days")
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # Show forecast table
        st.subheader("Forecast Details")
        st.dataframe(forecast_df, use_container_width=True)
        
        # Download forecast
        csv = forecast_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Forecast as CSV",
            data=csv,
            file_name=f'sales_forecast_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
            mime='text/csv'
        )
else:
    st.info("👈 Please upload your sales data or load sample data to get started.")

# Add some styling
st.markdown("""
    <style>
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)