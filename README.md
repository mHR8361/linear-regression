# Linear Regression

A Python implementation of simple linear regression using the Ordinary Least Squares (OLS) method.

## Overview

This project implements linear regression from scratch, fitting a straight line to data using the equation:

```
y = mx + b
```

where:
- `m` is the slope
- `b` is the y-intercept
- `y` is the dependent variable (target)
- `x` is the independent variable (feature)

## Features

- ✅ Pure Python implementation with NumPy
- ✅ Ordinary Least Squares (OLS) method
- ✅ Coefficient of determination (R²) calculation
- ✅ Comprehensive test suite
- ✅ Examples with visualizations
- ✅ Well-documented code

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mHR8361/linear-regression.git
cd linear-regression
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Optional (for visualizations):
```bash
pip install matplotlib
```

## Usage

### Basic Example

```python
import numpy as np
from linear_regression import LinearRegression

# Create sample data
X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

# Create and fit the model
model = LinearRegression()
model.fit(X, y)

# Make predictions
predictions = model.predict([6, 7, 8])
print(predictions)  # [12. 14. 16.]

# Get model parameters
params = model.get_params()
print(f"Slope: {params['slope']}")
print(f"Intercept: {params['intercept']}")
print(f"R²: {params['r_squared']}")
```

### Running Examples

The repository includes several examples demonstrating different use cases:

```bash
python examples.py
```

This will generate:
- Perfect linear fit example
- Noisy data example
- Real-world house prices example
- Negative correlation example

## Testing

Run the test suite:

```bash
python -m unittest test_linear_regression.py -v
```

Or simply:

```bash
python test_linear_regression.py
```

## API Reference

### `LinearRegression`

Main class for linear regression.

#### Methods

**`fit(X, y)`**
- Fits the model to training data
- **Parameters:**
  - `X`: array-like, independent variable
  - `y`: array-like, dependent variable
- **Returns:** self (for method chaining)

**`predict(X)`**
- Makes predictions using the fitted model
- **Parameters:**
  - `X`: array-like, values to predict
- **Returns:** numpy array of predictions

**`score(X, y)`**
- Calculates R² score for the given data
- **Parameters:**
  - `X`: array-like, test samples
  - `y`: array-like, true values
- **Returns:** R² score (float)

**`get_params()`**
- Returns model parameters
- **Returns:** dict with 'slope', 'intercept', 'r_squared'

## Mathematical Background

### Ordinary Least Squares (OLS)

The slope and intercept are calculated using:

```
slope (m) = Σ((x - x_mean) * (y - y_mean)) / Σ((x - x_mean)²)
intercept (b) = y_mean - m * x_mean
```

### R² Score (Coefficient of Determination)

```
R² = 1 - (SS_res / SS_tot)
```

where:
- `SS_res` = Σ(y_i - y_pred_i)² (residual sum of squares)
- `SS_tot` = Σ(y_i - y_mean)² (total sum of squares)

R² ranges from 0 to 1, where:
- 1.0 = perfect fit
- 0.0 = model is no better than using the mean

## Project Structure

```
linear-regression/
├── linear_regression.py      # Main implementation
├── test_linear_regression.py # Test suite
├── examples.py                # Usage examples
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## Contributing

This is a practice and educational project. Feel free to fork and experiment!

## License

This project is open source and available for educational purposes.
