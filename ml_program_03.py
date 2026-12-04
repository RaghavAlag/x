# Program 03: Principal Component Analysis - Iris Dataset
"""Scale Iris measurements and project them onto two principal components."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def project_iris():
    """Return the two-dimensional PCA projection and source dataset."""
    iris = load_iris()
    scaled_features = StandardScaler().fit_transform(iris.data)
    pca = PCA(n_components=2)
    projection = pca.fit_transform(scaled_features)
    return projection, iris, pca.explained_variance_ratio_


def main() -> None:
    projection, iris, variance_ratio = project_iris()
    print("Explained variance ratio:", variance_ratio.round(3))

    for label, name in enumerate(iris.target_names):
        selected = iris.target == label
        plt.scatter(
            projection[selected, 0],
            projection[selected, 1],
            label=name,
            alpha=0.75,
        )
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("PCA projection of the Iris dataset")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
