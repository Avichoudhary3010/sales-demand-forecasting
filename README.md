# Sales Demand Forecasting System

A comprehensive sales demand forecasting system that helps businesses predict future product sales based on historical data.

## Features

- Data preprocessing and feature engineering
- Exploratory data analysis with visualizations
- Multiple forecasting models (Linear Regression, Random Forest, XGBoost, ARIMA, LSTM)
- Model evaluation and comparison
- Interactive web interface using Streamlit
- Model explainability with SHAP values

## Project Structure

```
sales_forecasting/
├── data/                    # Raw and processed data
├── notebooks/               # Jupyter notebooks for EDA and experimentation
├── reports/                 # Generated reports and figures
├── src/                     # Source code
│   ├── data/                # Data loading and preprocessing
│   ├── models/              # Model implementations
│   └── utils/               # Utility functions
├── app.py                   # Streamlit web application
├── requirements.txt          # Python dependencies
└── README.md                # Project documentation
```

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd sales_forecasting
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\\venv\\Scripts\\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place your sales data in the `data/` directory
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open your browser and navigate to `http://localhost:8501`

## Data Format

Prepare your sales data in CSV format with the following columns:
- `Date`: Date of the sale (YYYY-MM-DD)
- `Product_ID`: Unique product identifier
- `Store`: Store or region identifier
- `Sales_Quantity`: Number of units sold
- `Price`: Product price
- `Promotion`: Whether there was a promotion (Yes/No)
- `Holiday`: Whether it was a holiday (Yes/No)

## License

This project is licensed under the MIT License - see the LICENSE file for details.
