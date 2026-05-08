import pandas as pd
import numpy as np

def preprocess_data(data):
    """
    Preprocess the financial data: calculate returns, handle missing values.

    Parameters:
    data (pd.DataFrame): Raw financial data.

    Returns:
    pd.DataFrame: Preprocessed data with returns.
    """
    # Assuming data has 'Adj Close' for adjusted close prices
    if 'Adj Close' in data.columns:
        prices = data['Adj Close']
    else:
        prices = data['Close']
    
    # Calculate daily returns
    returns = prices.pct_change().dropna()
    
    return returns

if __name__ == "__main__":
    data = pd.read_csv('../data/historical_data.csv', index_col=0, parse_dates=True)
    returns = preprocess_data(data)
    returns.to_csv('../data/returns.csv')
    print("Data preprocessed and saved.")