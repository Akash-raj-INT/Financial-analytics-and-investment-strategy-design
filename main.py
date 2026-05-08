from src.data_fetch import fetch_data
from src.preprocessing import preprocess_data
from src.forecasting import forecast_returns_arima
from src.portfolio_optimization import optimize_portfolio
from src.evaluation import calculate_sharpe_ratio, calculate_max_drawdown
import pandas as pd
import numpy as np

def main():
    # Fetch data
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    data = fetch_data(tickers, '2020-01-01', '2023-01-01')
    data.to_csv('data/historical_data.csv')
    
    # Preprocess
    returns = preprocess_data(data)
    returns.to_csv('data/returns.csv')
    
    # Forecast (simplified for one asset)
    ret_series = returns.iloc[:, 0]
    forecast = forecast_returns_arima(ret_series, steps=30)
    
    # For simplicity, use historical mean and cov for optimization
    expected_returns = returns.mean().values
    cov_matrix = returns.cov().values
    
    # Optimize
    weights = optimize_portfolio(expected_returns, cov_matrix)
    
    # Evaluate (using historical returns with weights)
    portfolio_returns = returns.dot(weights)
    sharpe = calculate_sharpe_ratio(portfolio_returns.values)
    mdd = calculate_max_drawdown(portfolio_returns.values)
    
    print(f"Optimal Weights: {weights}")
    print(f"Sharpe Ratio: {sharpe}")
    print(f"Max Drawdown: {mdd}")

if __name__ == "__main__":
    main()