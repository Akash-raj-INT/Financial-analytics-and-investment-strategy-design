import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.linear_model import LinearRegression
import numpy as np

def forecast_returns_arima(returns, steps=30):
    """
    Forecast future returns using ARIMA.

    Parameters:
    returns (pd.Series): Historical returns.
    steps (int): Number of steps to forecast.

    Returns:
    np.array: Forecasted returns.
    """
    model = ARIMA(returns, order=(5,1,0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return forecast

def forecast_returns_ml(returns, steps=30):
    """
    Simple ML forecast using linear regression on lagged returns.

    Parameters:
    returns (pd.Series): Historical returns.
    steps (int): Number of steps to forecast.

    Returns:
    np.array: Forecasted returns.
    """
    # Create lagged features
    df = pd.DataFrame(returns)
    for i in range(1, 6):
        df[f'lag_{i}'] = df.iloc[:, 0].shift(i)
    df = df.dropna()
    
    X = df.drop(df.columns[0], axis=1)
    y = df.iloc[:, 0]
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Forecast by predicting next values iteratively
    forecasts = []
    last_row = X.iloc[-1].values.reshape(1, -1)
    for _ in range(steps):
        pred = model.predict(last_row)[0]
        forecasts.append(pred)
        last_row = np.roll(last_row, -1)
        last_row[-1] = pred
    
    return np.array(forecasts)

if __name__ == "__main__":
    returns = pd.read_csv('../data/returns.csv', index_col=0, parse_dates=True)
    # Assuming single asset for simplicity
    ret_series = returns.iloc[:, 0]
    forecast_arima = forecast_returns_arima(ret_series)
    forecast_ml = forecast_returns_ml(ret_series)
    print("Forecasts generated.")