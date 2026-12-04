# Program 06: Polynomial Regression
"""Fit a polynomial regression curve to reproducible synthetic data."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression


def make_polynomial_data(samples: int = 120, seed: int = 42):
    """Create noisy observations from a quadratic relationship."""
    if samples < 4:
        raise ValueError("At least four samples are required.")
    rng = np.random.default_rng(seed)
    features = np.linspace(-3, 3, samples).reshape(-1, 1)
    target = 0.5 * features[:, 0] ** 2 + 2 * features[:, 0] + 1
    target += rng.normal(0, 1.5, size=samples)
    return features, target


def fit_polynomial_regression(degree: int = 2):
    """Fit a polynomial model and return it with test metrics and data."""
    features, target = make_polynomial_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42
    )
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression(),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    return model, metrics, features, target


def main() -> None:
    model, metrics, features, target = fit_polynomial_regression()
    print(f"Test RMSE: {metrics['rmse']:.3f}")
    print(f"Test R-squared: {metrics['r2']:.3f}")

    order = np.argsort(features[:, 0])
    plt.scatter(features[:, 0], target, label="observations", alpha=0.6)
    plt.plot(
        features[order, 0],
        model.predict(features[order]),
        color="red",
        label="degree-two fit",
    )
    plt.xlabel("Input")
    plt.ylabel("Target")
    plt.title("Polynomial regression")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
