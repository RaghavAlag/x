# PROGRAM 9: DECISION TREE

import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
lbl = ['Malignant', 'Benign']
sns.heatmap(X.corr(), cmap='coolwarm'); plt.show()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                    random_state=42, stratify=y)
dt = DecisionTreeClassifier(max_depth=4, min_samples_split=5, min_samples_leaf=2,
                            random_state=42).fit(X_train, y_train)
y_pred = dt.predict(X_test)

for m in [accuracy_score, precision_score, recall_score, f1_score]:
    print(f"{m.__name__}: {m(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=lbl))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=lbl, cmap='Blues')
plt.show()
plt.figure(figsize=(20, 10))
plot_tree(dt, feature_names=list(X.columns), class_names=lbl, filled=True); plt.show()

new = pd.DataFrame([X.mean() * 1.5, X.mean() * 0.7, X.mean() * 1.2])
for i, p in enumerate(dt.predict_proba(new), 1):
    print(f"Sample {i}: Predicted = {lbl[p.argmax()]}, Confidence = {p.max():.4f}")
    print(f" Probabilities: Malignant = {p[0]:.4f}, Benign = {p[1]:.4f}")
