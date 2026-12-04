# Program 02: Correlation Matrix - Iris Dataset
"""Calculate and display correlations between Iris measurements."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris


def iris_correlation_matrix() -> pd.DataFrame:
    """Return the feature correlation matrix for the Iris dataset."""
    iris = load_iris()
    frame = pd.DataFrame(iris.data, columns=iris.feature_names)
    return frame.corr()


def main() -> None:
    correlation = iris_correlation_matrix()
    print(correlation.round(3))

    figure, axis = plt.subplots()
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(correlation.index)), correlation.index)
    axis.set_title("Iris feature correlation matrix")
    figure.colorbar(image, ax=axis, label="Correlation")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
