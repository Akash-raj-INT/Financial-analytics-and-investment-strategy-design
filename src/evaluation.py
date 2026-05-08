import numpy as np
import pandas as pd

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """
    Calculate Sharpe ratio.

    Parameters:
    returns (np.array): Portfolio returns.
    risk_free_rate (float): Risk-free rate.

    Returns:
    float: Sharpe ratio.
    """
    excess_returns = returns - risk_free_rate / 252  # Assuming daily
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

def calculate_max_drawdown(returns):
    """
    Calculate maximum drawdown.

    Parameters:
    returns (np.array): Portfolio returns.

    Returns:
    float: Max drawdown.
    """
    cumulative = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - peak) / peak
    return np.min(drawdown)

if __name__ == "__main__":
    # Example returns
    returns = np.random.normal(0.001, 0.02, 1000)
    sharpe = calculate_sharpe_ratio(returns)
    mdd = calculate_max_drawdown(returns)
    print(f"Sharpe Ratio: {sharpe}, Max Drawdown: {mdd}")