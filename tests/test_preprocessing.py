import unittest
from src.preprocessing import preprocess_data
import pandas as pd
import numpy as np

class TestPreprocessing(unittest.TestCase):
    def test_preprocess_data(self):
        # Mock data
        data = pd.DataFrame({'Close': [100, 101, 102, 103]})
        returns = preprocess_data(data)
        expected = pd.Series([0.01, 0.009901, 0.009804], index=[1,2,3])
        pd.testing.assert_series_equal(returns, expected, atol=1e-5)

if __name__ == '__main__':
    unittest.main()