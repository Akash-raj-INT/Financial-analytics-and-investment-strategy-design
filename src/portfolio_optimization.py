import cvxpy as cp
import numpy as np
from scipy.optimize import minimize

def optimize_portfolio(expected_returns, cov_matrix, risk_free_rate=0.02):
    """
    Optimize portfolio using Markowitz model to maximize Sharpe ratio.

    Parameters:
    expected_returns (np.array): Expected returns for assets.
    cov_matrix (np.array): Covariance matrix.
    risk_free_rate (float): Risk-free rate.

    Returns:
    np.array: Optimal weights.
    """
    def negative_sharpe(weights):
        ret = np.dot(weights, expected_returns)
        std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return -(ret - risk_free_rate) / std
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(len(expected_returns)))
    initial_weights = np.array([1/len(expected_returns)] * len(expected_returns))
    
    result = minimize(negative_sharpe, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x

if __name__ == "__main__":
    # Example data
    expected_returns = np.array([0.1, 0.08, 0.12])
    cov_matrix = np.array([[0.1, 0.02, 0.01],
                           [0.02, 0.08, 0.03],
                           [0.01, 0.03, 0.12]])
    weights = optimize_portfolio(expected_returns, cov_matrix)
    print("Optimal weights:", weights)