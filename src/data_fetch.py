import yfinance as yf
import pandas as pd

def fetch_data(tickers, start_date, end_date):
    """
    Fetch historical stock data for given tickers.

    Parameters:
    tickers (list): List of stock tickers.
    start_date (str): Start date in 'YYYY-MM-DD' format.
    end_date (str): End date in 'YYYY-MM-DD' format.

    Returns:
    pd.DataFrame: DataFrame with historical data.
    """
    data = yf.download(tickers, start=start_date, end=end_date)
    return data

if __name__ == "__main__":
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    data = fetch_data(tickers, '2020-01-01', '2023-01-01')
    data.to_csv('../data/historical_data.csv')
    print("Data fetched and saved.")