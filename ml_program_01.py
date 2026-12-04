# Program 01: Exploratory Data Analysis - California Housing
"""Explore summary statistics and distributions in California Housing."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_housing_frame() -> pd.DataFrame:
    """Fetch California Housing as a pandas DataFrame."""
    return fetch_california_housing(as_frame=True).frame.copy()


def main() -> None:
    housing = load_housing_frame()
    print("First five rows:")
    print(housing.head())
    print("\nSummary statistics:")
    print(housing.describe().round(2))
    print("\nMissing values:")
    print(housing.isna().sum())

    housing["MedHouseVal"].hist(bins=30, edgecolor="black")
    plt.title("California Housing: median house value")
    plt.xlabel("Median value (hundreds of thousands of dollars)")
    plt.ylabel("Number of districts")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
