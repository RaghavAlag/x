# Program 05: Linear Regression - California Housing Dataset
"""Fit and evaluate a linear regression model for California house values."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def fit_housing_regression() -> dict[str, float]:
    """Train a linear model and return test-set RMSE and R-squared."""
    housing = fetch_california_housing()
    features_train, features_test, target_train, target_test = train_test_split(
        housing.data,
        housing.target,
        test_size=0.2,
        random_state=42,
    )
    model = LinearRegression()
    model.fit(features_train, target_train)
    predictions = model.predict(features_test)
    return {
        "rmse": float(np.sqrt(mean_squared_error(target_test, predictions))),
        "r2": float(r2_score(target_test, predictions)),
    }


def main() -> None:
    metrics = fit_housing_regression()
    print(f"Test RMSE: {metrics['rmse']:.3f}")
    print(f"Test R-squared: {metrics['r2']:.3f}")


if __name__ == "__main__":
    main()
