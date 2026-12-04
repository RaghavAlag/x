# PROGRAM 7: LOGISTIC REGRESSION

import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)

url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
df = pd.get_dummies(pd.read_csv(url).drop(columns='Name'), drop_first=True, dtype=int)
sns.heatmap(df.corr(), annot=True, fmt='.1f', cmap='coolwarm'); plt.show()

X, y = df.drop(columns='Survived'), df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

for m in [accuracy_score, precision_score, recall_score, f1_score]:
    print(f"{m.__name__}: {m(y_test, y_pred):.4f}")
print(f"roc_auc_score: {roc_auc_score(y_test, y_prob):.4f}")
print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap='Blues'); plt.show()
RocCurveDisplay.from_predictions(y_test, y_prob); plt.show()
