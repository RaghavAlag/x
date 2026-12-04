# PROGRAM 11: ENSEMBLE LEARNING

import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (VotingClassifier, BaggingClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
sns.heatmap(X.corr(), cmap='coolwarm'); plt.show()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                    random_state=42, stratify=y)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

models = {
    'Voting': VotingClassifier([('dt', DT(max_depth=3, random_state=42)),
                                ('lr', LogisticRegression(max_iter=1000)),
                                ('knn', KNeighborsClassifier()),
                                ('svm', SVC())]),
    'Bagging': BaggingClassifier(DT(), n_estimators=50, random_state=42),
    'AdaBoost': AdaBoostClassifier(DT(max_depth=1), n_estimators=50, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42)}

acc = {}
for name, model in models.items():
    acc[name] = accuracy_score(y_test, model.fit(X_train, y_train).predict(X_test))
    cv = cross_val_score(model, X_train, y_train, cv=5)
    print(f"{name}: Accuracy = {acc[name]:.4f} | CV = {cv.mean():.4f} (+/- {cv.std():.4f})")

pd.Series(acc).plot.bar(ylim=(0.9, 1), rot=15, title='Test Accuracy'); plt.show()
