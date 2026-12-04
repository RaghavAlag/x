# PROGRAM 10: EXPECTATION-MAXIMIZATION

import numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import multivariate_normal

np.random.seed(42)
X = np.vstack([np.random.multivariate_normal([0, 0], np.eye(2), 50),
               np.random.multivariate_normal([5, 5], np.eye(2), 50)])
k, n = 2, len(X)
means = np.random.rand(k, 2) * 5
covs = np.array([np.eye(2)] * k)
weights = np.ones(k) / k
sns.heatmap(np.corrcoef(X.T), annot=True, cmap='coolwarm'); plt.show()

def show(title, colors='gray'):
    plt.scatter(X[:, 0], X[:, 1], c=colors)
    plt.scatter(means[:, 0], means[:, 1], c='red', marker='x', s=100)
    plt.title(title); plt.show()

show("Initial Data & Means")
for it in range(10):
    # E-step
    r = np.array([weights[j] * multivariate_normal.pdf(X, means[j], covs[j])
                  for j in range(k)]).T
    r /= r.sum(axis=1, keepdims=True)
    # M-step
    for j in range(k):
        Nj = r[:, j].sum()
        means[j] = (r[:, [j]] * X).sum(axis=0) / Nj
        diff = X - means[j]
        covs[j] = (r[:, [j]] * diff).T @ diff / Nj
        weights[j] = Nj / n
    show(f"Iteration {it + 1}", r.argmax(axis=1))

print("Final means:\n", means.round(2))
print("Final cluster assignments:", r.argmax(axis=1))
