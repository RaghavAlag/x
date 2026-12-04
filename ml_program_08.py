# PROGRAM 8: k-NEAREST NEIGHBOURS

import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

iris = load_iris(as_frame=True)
X, y, names = iris.data, iris.target, iris.target_names
sns.heatmap(X.corr(), annot=True, cmap='coolwarm'); plt.show()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                    random_state=42, stratify=y)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred = knn.predict(X_test)
print(f"Accuracy with k=5: {accuracy_score(y_test, y_pred):.4f}")

res = pd.DataFrame({'Actual': names[y_test], 'Predicted': names[y_pred]}, index=y_test.index)
res[[f'P({n})' for n in names]] = knn.predict_proba(X_test)
res['Correct'] = res['Actual'] == res['Predicted']
print("CORRECT PREDICTIONS:", res['Correct'].sum(), "/", len(res))
print(res[res['Correct']].head(10))
print("WRONG PREDICTIONS:", (~res['Correct']).sum(), "/", len(res))
print(res[~res['Correct']])
print(classification_report(y_test, y_pred, target_names=names))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=names, cmap='Blues')
plt.show()
plt.scatter(X_test[:, 2], X_test[:, 3], c=res['Correct'], cmap='RdYlGn')
plt.title('Green = correct, Red = wrong'); plt.show()
