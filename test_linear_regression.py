"""
Unit tests for Linear Regression implementation
"""

import unittest
import numpy as np
from linear_regression import LinearRegression


class TestLinearRegression(unittest.TestCase):
    """Test cases for the LinearRegression class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model = LinearRegression()
    
    def test_initialization(self):
        """Test that model initializes with None values."""
        self.assertIsNone(self.model.slope)
        self.assertIsNone(self.model.intercept)
        self.assertIsNone(self.model.r_squared)
    
    def test_simple_fit(self):
        """Test fitting a simple linear relationship."""
        # y = 2x + 1
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([3, 5, 7, 9, 11])
        
        self.model.fit(X, y)
        
        # Check slope and intercept
        self.assertAlmostEqual(self.model.slope, 2.0, places=10)
        self.assertAlmostEqual(self.model.intercept, 1.0, places=10)
        self.assertAlmostEqual(self.model.r_squared, 1.0, places=10)
    
    def test_fit_with_noise(self):
        """Test fitting data with some noise."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([2.1, 4.2, 5.9, 8.1, 10.0])
        
        self.model.fit(X, y)
        
        # Should be close to y = 2x
        self.assertAlmostEqual(self.model.slope, 2.0, delta=0.1)
        self.assertAlmostEqual(self.model.intercept, 0.0, delta=0.5)
        self.assertGreater(self.model.r_squared, 0.99)
    
    def test_negative_slope(self):
        """Test fitting with negative slope."""
        # y = -3x + 10
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([7, 4, 1, -2, -5])
        
        self.model.fit(X, y)
        
        self.assertAlmostEqual(self.model.slope, -3.0, places=10)
        self.assertAlmostEqual(self.model.intercept, 10.0, places=10)
        self.assertAlmostEqual(self.model.r_squared, 1.0, places=10)
    
    def test_predict(self):
        """Test prediction after fitting."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([3, 5, 7, 9, 11])
        
        self.model.fit(X, y)
        
        # Test predictions
        predictions = self.model.predict([6, 7, 8])
        expected = np.array([13, 15, 17])
        
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_predict_single_value(self):
        """Test prediction with a single value."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        self.model.fit(X, y)
        
        prediction = self.model.predict([3])
        self.assertAlmostEqual(prediction[0], 6.0, places=10)
    
    def test_predict_before_fit_raises_error(self):
        """Test that prediction before fitting raises an error."""
        with self.assertRaises(RuntimeError):
            self.model.predict([1, 2, 3])
    
    def test_fit_with_different_lengths_raises_error(self):
        """Test that fitting with different length arrays raises an error."""
        X = np.array([1, 2, 3])
        y = np.array([1, 2])
        
        with self.assertRaises(ValueError):
            self.model.fit(X, y)
    
    def test_fit_with_insufficient_data_raises_error(self):
        """Test that fitting with less than 2 points raises an error."""
        X = np.array([1])
        y = np.array([2])
        
        with self.assertRaises(ValueError):
            self.model.fit(X, y)
    
    def test_fit_with_identical_x_values_raises_error(self):
        """Test that fitting with all identical X values raises an error."""
        X = np.array([5, 5, 5, 5])
        y = np.array([1, 2, 3, 4])
        
        with self.assertRaises(ValueError):
            self.model.fit(X, y)
    
    def test_score_method(self):
        """Test the score method."""
        X_train = np.array([1, 2, 3, 4, 5])
        y_train = np.array([2, 4, 6, 8, 10])
        
        self.model.fit(X_train, y_train)
        
        # Test on same data (should give perfect score)
        score = self.model.score(X_train, y_train)
        self.assertAlmostEqual(score, 1.0, places=10)
        
        # Test on new data
        X_test = np.array([6, 7, 8])
        y_test = np.array([12, 14, 16])
        score = self.model.score(X_test, y_test)
        self.assertAlmostEqual(score, 1.0, places=10)
    
    def test_score_before_fit_raises_error(self):
        """Test that score before fitting raises an error."""
        with self.assertRaises(RuntimeError):
            self.model.score([1, 2], [2, 4])
    
    def test_get_params(self):
        """Test getting model parameters."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        self.model.fit(X, y)
        params = self.model.get_params()
        
        self.assertIn('slope', params)
        self.assertIn('intercept', params)
        self.assertIn('r_squared', params)
        self.assertAlmostEqual(params['slope'], 2.0, places=10)
        self.assertAlmostEqual(params['intercept'], 0.0, places=10)
    
    def test_get_params_before_fit_raises_error(self):
        """Test that get_params before fitting raises an error."""
        with self.assertRaises(RuntimeError):
            self.model.get_params()
    
    def test_method_chaining(self):
        """Test that fit returns self for method chaining."""
        X = np.array([1, 2, 3])
        y = np.array([2, 4, 6])
        
        result = self.model.fit(X, y)
        self.assertIs(result, self.model)
    
    def test_repr_not_fitted(self):
        """Test string representation of unfitted model."""
        repr_str = repr(self.model)
        self.assertIn("not fitted", repr_str)
    
    def test_repr_fitted(self):
        """Test string representation of fitted model."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])
        
        self.model.fit(X, y)
        repr_str = repr(self.model)
        
        self.assertIn("slope=", repr_str)
        self.assertIn("intercept=", repr_str)
        self.assertIn("R²=", repr_str)
    
    def test_horizontal_line(self):
        """Test fitting a horizontal line (slope = 0)."""
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([5, 5, 5, 5, 5])
        
        self.model.fit(X, y)
        
        self.assertAlmostEqual(self.model.slope, 0.0, places=10)
        self.assertAlmostEqual(self.model.intercept, 5.0, places=10)
        self.assertAlmostEqual(self.model.r_squared, 1.0, places=10)
    
    def test_float_inputs(self):
        """Test that model works with float inputs."""
        X = np.array([1.5, 2.5, 3.5, 4.5])
        y = np.array([3.0, 5.0, 7.0, 9.0])
        
        self.model.fit(X, y)
        
        self.assertAlmostEqual(self.model.slope, 2.0, places=10)
        self.assertAlmostEqual(self.model.intercept, 0.0, places=10)
    
    def test_negative_values(self):
        """Test with negative X and y values."""
        X = np.array([-5, -3, -1, 1, 3])
        y = np.array([-10, -6, -2, 2, 6])
        
        self.model.fit(X, y)
        
        self.assertAlmostEqual(self.model.slope, 2.0, places=10)
        self.assertAlmostEqual(self.model.intercept, 0.0, places=10)
    
    def test_list_inputs(self):
        """Test that model accepts list inputs."""
        X = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]
        
        self.model.fit(X, y)
        
        self.assertAlmostEqual(self.model.slope, 2.0, places=10)
        predictions = self.model.predict([6, 7])
        self.assertAlmostEqual(predictions[0], 12.0, places=10)


class TestLinearRegressionEdgeCases(unittest.TestCase):
    """Test edge cases for LinearRegression."""
    
    def test_two_points_perfect_fit(self):
        """Test with exactly 2 points (minimum required)."""
        model = LinearRegression()
        X = np.array([1, 2])
        y = np.array([3, 5])
        
        model.fit(X, y)
        
        self.assertAlmostEqual(model.slope, 2.0, places=10)
        self.assertAlmostEqual(model.intercept, 1.0, places=10)
        self.assertAlmostEqual(model.r_squared, 1.0, places=10)
    
    def test_large_values(self):
        """Test with large values."""
        model = LinearRegression()
        X = np.array([1000, 2000, 3000, 4000, 5000])
        y = np.array([2000, 4000, 6000, 8000, 10000])
        
        model.fit(X, y)
        
        self.assertAlmostEqual(model.slope, 2.0, places=10)
        self.assertAlmostEqual(model.intercept, 0.0, places=8)
    
    def test_very_small_values(self):
        """Test with very small values."""
        model = LinearRegression()
        X = np.array([0.001, 0.002, 0.003, 0.004, 0.005])
        y = np.array([0.002, 0.004, 0.006, 0.008, 0.010])
        
        model.fit(X, y)
        
        self.assertAlmostEqual(model.slope, 2.0, places=10)
        self.assertAlmostEqual(model.intercept, 0.0, places=10)
    
    def test_perfect_vertical_scatter(self):
        """Test R² with random data (should be low)."""
        model = LinearRegression()
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([5, 2, 8, 1, 9])  # Random-ish values
        
        model.fit(X, y)
        
        # R² should be relatively low for scattered data
        self.assertLess(model.r_squared, 0.5)


if __name__ == '__main__':
    unittest.main()
