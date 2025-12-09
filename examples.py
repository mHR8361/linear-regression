"""
Example usage of the Linear Regression implementation

This script demonstrates how to use the LinearRegression class
with various examples including visualization.
"""

import numpy as np
from linear_regression import LinearRegression

# Try to import matplotlib for visualization
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Note: matplotlib not available. Skipping visualizations.")


def example_1_perfect_fit():
    """Example 1: Perfect linear fit with y = 2x + 1"""
    print("\n" + "="*60)
    print("Example 1: Perfect Linear Fit (y = 2x + 1)")
    print("="*60)
    
    # Create data with perfect linear relationship
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    y = 2 * X + 1
    
    # Fit the model
    model = LinearRegression()
    model.fit(X, y)
    
    # Display results
    print(f"\nFitted model: {model}")
    params = model.get_params()
    print(f"Slope: {params['slope']:.4f}")
    print(f"Intercept: {params['intercept']:.4f}")
    print(f"R² Score: {params['r_squared']:.4f}")
    
    # Make predictions
    X_new = np.array([11, 12, 13])
    y_pred = model.predict(X_new)
    print(f"\nPredictions for X={X_new}:")
    for x, y in zip(X_new, y_pred):
        print(f"  X={x}: y={y:.2f}")
    
    # Visualize if matplotlib is available
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(10, 6))
        plt.scatter(X, y, color='blue', label='Training data', s=100)
        plt.plot(X, model.predict(X), color='red', label='Fitted line', linewidth=2)
        plt.scatter(X_new, y_pred, color='green', marker='x', s=100, label='Predictions')
        plt.xlabel('X')
        plt.ylabel('y')
        plt.title('Example 1: Perfect Linear Fit (y = 2x + 1)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('example_1_perfect_fit.png', dpi=100, bbox_inches='tight')
        print("\nPlot saved as 'example_1_perfect_fit.png'")
        plt.close()


def example_2_noisy_data():
    """Example 2: Linear fit with noisy data"""
    print("\n" + "="*60)
    print("Example 2: Linear Fit with Noisy Data")
    print("="*60)
    
    # Create data with noise
    np.random.seed(42)
    X = np.linspace(0, 10, 50)
    y = 3 * X - 5 + np.random.normal(0, 2, 50)  # y ≈ 3x - 5 with noise
    
    # Fit the model
    model = LinearRegression()
    model.fit(X, y)
    
    # Display results
    print(f"\nFitted model: {model}")
    print(f"True relationship: y = 3x - 5")
    params = model.get_params()
    print(f"Estimated slope: {params['slope']:.4f} (true: 3.0)")
    print(f"Estimated intercept: {params['intercept']:.4f} (true: -5.0)")
    print(f"R² Score: {params['r_squared']:.4f}")
    
    # Visualize if matplotlib is available
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(10, 6))
        plt.scatter(X, y, color='blue', alpha=0.5, label='Noisy data')
        plt.plot(X, model.predict(X), color='red', label='Fitted line', linewidth=2)
        plt.plot(X, 3*X - 5, color='green', linestyle='--', label='True line', linewidth=2)
        plt.xlabel('X')
        plt.ylabel('y')
        plt.title('Example 2: Linear Fit with Noisy Data')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('example_2_noisy_data.png', dpi=100, bbox_inches='tight')
        print("\nPlot saved as 'example_2_noisy_data.png'")
        plt.close()


def example_3_real_world():
    """Example 3: Real-world example - House prices vs. size"""
    print("\n" + "="*60)
    print("Example 3: House Prices vs. Size")
    print("="*60)
    
    # Simulated house data: size in sq ft, price in $1000s
    house_sizes = np.array([800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600])
    house_prices = np.array([180, 220, 260, 290, 330, 360, 400, 430, 470, 500])
    
    # Fit the model
    model = LinearRegression()
    model.fit(house_sizes, house_prices)
    
    # Display results
    print(f"\nFitted model: {model}")
    params = model.get_params()
    print(f"\nPrice increase per sq ft: ${params['slope']*1000:.2f}")
    print(f"Base price: ${params['intercept']*1000:.2f}")
    print(f"R² Score: {params['r_squared']:.4f}")
    
    # Predict for new house sizes
    new_sizes = np.array([1500, 2100, 2800])
    predicted_prices = model.predict(new_sizes)
    print(f"\nPrice predictions:")
    for size, price in zip(new_sizes, predicted_prices):
        print(f"  {size} sq ft: ${price*1000:.2f}")
    
    # Visualize if matplotlib is available
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(10, 6))
        plt.scatter(house_sizes, house_prices, color='blue', s=100, label='Actual prices')
        plt.plot(house_sizes, model.predict(house_sizes), color='red', linewidth=2, label='Fitted line')
        plt.scatter(new_sizes, predicted_prices, color='green', marker='x', s=150, label='Predictions')
        plt.xlabel('House Size (sq ft)')
        plt.ylabel('Price ($1000s)')
        plt.title('Example 3: House Prices vs. Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('example_3_real_world.png', dpi=100, bbox_inches='tight')
        print("\nPlot saved as 'example_3_real_world.png'")
        plt.close()


def example_4_negative_correlation():
    """Example 4: Negative correlation"""
    print("\n" + "="*60)
    print("Example 4: Negative Correlation (Temperature vs. Heating Cost)")
    print("="*60)
    
    # Temperature (°F) vs. Heating cost ($)
    temperature = np.array([20, 25, 30, 35, 40, 45, 50, 55, 60, 65])
    heating_cost = np.array([200, 185, 170, 155, 140, 125, 110, 95, 80, 65])
    
    # Fit the model
    model = LinearRegression()
    model.fit(temperature, heating_cost)
    
    # Display results
    print(f"\nFitted model: {model}")
    params = model.get_params()
    print(f"\nCost decrease per degree: ${-params['slope']:.2f}")
    print(f"R² Score: {params['r_squared']:.4f}")
    
    # Predict for new temperatures
    new_temps = np.array([28, 42, 58])
    predicted_costs = model.predict(new_temps)
    print(f"\nCost predictions:")
    for temp, cost in zip(new_temps, predicted_costs):
        print(f"  {temp}°F: ${cost:.2f}")
    
    # Visualize if matplotlib is available
    if MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(10, 6))
        plt.scatter(temperature, heating_cost, color='blue', s=100, label='Actual costs')
        plt.plot(temperature, model.predict(temperature), color='red', linewidth=2, label='Fitted line')
        plt.scatter(new_temps, predicted_costs, color='green', marker='x', s=150, label='Predictions')
        plt.xlabel('Temperature (°F)')
        plt.ylabel('Heating Cost ($)')
        plt.title('Example 4: Negative Correlation')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('example_4_negative_correlation.png', dpi=100, bbox_inches='tight')
        print("\nPlot saved as 'example_4_negative_correlation.png'")
        plt.close()


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("LINEAR REGRESSION EXAMPLES")
    print("="*60)
    
    example_1_perfect_fit()
    example_2_noisy_data()
    example_3_real_world()
    example_4_negative_correlation()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
