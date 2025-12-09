"""
Linear Regression Implementation

This module implements simple linear regression using the least squares method.
"""

import numpy as np


class LinearRegression:
    """
    Simple Linear Regression model using Ordinary Least Squares (OLS).
    
    This class implements linear regression for fitting a straight line 
    to data: y = mx + b, where m is the slope and b is the intercept.
    
    Attributes:
        slope (float): The slope (m) of the fitted line
        intercept (float): The y-intercept (b) of the fitted line
        r_squared (float): Coefficient of determination (R²) score
    """
    
    def __init__(self):
        """Initialize the LinearRegression model."""
        self.slope = None
        self.intercept = None
        self.r_squared = None
    
    def fit(self, X, y):
        """
        Fit the linear regression model to the training data.
        
        Uses the Ordinary Least Squares (OLS) method to calculate:
        - slope (m) = Σ((x - x_mean) * (y - y_mean)) / Σ((x - x_mean)²)
        - intercept (b) = y_mean - m * x_mean
        
        Args:
            X (array-like): Independent variable (features), shape (n_samples,)
            y (array-like): Dependent variable (target), shape (n_samples,)
        
        Returns:
            self: Returns the instance itself for method chaining
        
        Raises:
            ValueError: If X and y have different lengths or insufficient data
        """
        # Convert to numpy arrays
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        
        # Validate input
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(X) < 2:
            raise ValueError("Need at least 2 data points to fit a line")
        
        # Calculate means
        x_mean = np.mean(X)
        y_mean = np.mean(y)
        
        # Calculate slope using the least squares formula
        numerator = np.sum((X - x_mean) * (y - y_mean))
        denominator = np.sum((X - x_mean) ** 2)
        
        # Handle edge case where all X values are the same
        if denominator == 0:
            raise ValueError("Cannot fit line: all X values are identical")
        
        self.slope = numerator / denominator
        self.intercept = y_mean - self.slope * x_mean
        
        # Calculate R² score
        self._calculate_r_squared(X, y)
        
        return self
    
    def predict(self, X):
        """
        Predict using the linear model.
        
        Args:
            X (array-like): Independent variable values, shape (n_samples,)
        
        Returns:
            numpy.ndarray: Predicted values, shape (n_samples,)
        
        Raises:
            RuntimeError: If the model hasn't been fitted yet
        """
        if self.slope is None or self.intercept is None:
            raise RuntimeError("Model must be fitted before making predictions")
        
        X = np.array(X, dtype=float)
        return self.slope * X + self.intercept
    
    def _calculate_r_squared(self, X, y):
        """
        Calculate the coefficient of determination (R²).
        
        R² = 1 - (SS_res / SS_tot)
        where:
        - SS_res = Σ(y_i - y_pred_i)² (residual sum of squares)
        - SS_tot = Σ(y_i - y_mean)² (total sum of squares)
        
        Args:
            X (numpy.ndarray): Independent variable values
            y (numpy.ndarray): Dependent variable values
        """
        y_pred = self.predict(X)
        y_mean = np.mean(y)
        
        # Total sum of squares
        ss_tot = np.sum((y - y_mean) ** 2)
        
        # Residual sum of squares
        ss_res = np.sum((y - y_pred) ** 2)
        
        # R² score
        if ss_tot == 0:
            # Edge case: all y values are identical (constant)
            # Mathematically, R² is undefined in this case.
            # If our model also predicts this constant (ss_res == 0), we return 1.0
            # Otherwise, we return 0.0 as a practical default for this edge case
            self.r_squared = 1.0 if ss_res == 0 else 0.0
        else:
            self.r_squared = 1 - (ss_res / ss_tot)
    
    def score(self, X, y):
        """
        Return the coefficient of determination R² of the prediction.
        
        Args:
            X (array-like): Test samples
            y (array-like): True values for X
        
        Returns:
            float: R² score
        
        Raises:
            RuntimeError: If the model hasn't been fitted yet
        """
        if self.slope is None or self.intercept is None:
            raise RuntimeError("Model must be fitted before calculating score")
        
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        
        y_pred = self.predict(X)
        y_mean = np.mean(y)
        
        ss_tot = np.sum((y - y_mean) ** 2)
        ss_res = np.sum((y - y_pred) ** 2)
        
        if ss_tot == 0:
            # Edge case: all y values are identical
            # R² is mathematically undefined, but we return a practical default
            return 1.0 if ss_res == 0 else 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def get_params(self):
        """
        Get the parameters of the fitted model.
        
        Returns:
            dict: Dictionary containing 'slope', 'intercept', and 'r_squared'
        
        Raises:
            RuntimeError: If the model hasn't been fitted yet
        """
        if self.slope is None or self.intercept is None:
            raise RuntimeError("Model must be fitted before accessing parameters")
        
        return {
            'slope': self.slope,
            'intercept': self.intercept,
            'r_squared': self.r_squared
        }
    
    def __repr__(self):
        """String representation of the model."""
        if self.slope is None or self.intercept is None:
            return "LinearRegression(not fitted)"
        return f"LinearRegression(slope={self.slope:.4f}, intercept={self.intercept:.4f}, R²={self.r_squared:.4f})"
