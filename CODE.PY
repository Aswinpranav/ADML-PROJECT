import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from google.colab import files


# ---------- Upload File ----------
uploaded = files.upload()
filename = list(uploaded.keys())[0]

df = pd.read_csv(filename)


# ---------- Preprocess ----------
df = df.drop(columns=["CustomerID"])

df["Gender"] = df["Gender"].map({
"Male": 0,
"Female": 1
})

df["ScoreClass"] = pd.cut(
df["Spending Score (1-100)"],
bins=[0, 40, 70, 100],
labels=["Low", "Medium", "High"]
)


# ---------- Split ----------
X = df.drop(columns=["Spending Score (1-100)", "ScoreClass"])
y = df["ScoreClass"]

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42,
stratify=y
)


# ---------- Train Trees ----------
dt_gini = DecisionTreeClassifier(
criterion="gini",
random_state=42
)

dt_entropy = DecisionTreeClassifier(
criterion="entropy",
random_state=42
)

dt_gini.fit(X_train, y_train)
dt_entropy.fit(X_train, y_train)


# ---------- Predictions ----------
pred_gini = dt_gini.predict(X_test)
pred_entropy = dt_entropy.predict(X_test)

print("Gini Accuracy:", accuracy_score(y_test, pred_gini))
print("Entropy Accuracy:", accuracy_score(y_test, pred_entropy))

print("\nClassification Report")
print(classification_report(y_test, pred_entropy))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred_entropy))


# ---------- Grid Search ----------
param_grid = {
"max_depth": [3, 5, 7, 10, None],
"min_samples_split": [2, 5, 10],
"min_samples_leaf": [1, 2, 5]
}

grid = GridSearchCV(
DecisionTreeClassifier(criterion="entropy", random_state=42),
param_grid,
cv=5
)

grid.fit(X_train, y_train)

best_tree = grid.best_estimator_


# ---------- Pruned Tree ----------
pruned_pred = best_tree.predict(X_test)

print("\nPruned Accuracy:", accuracy_score(y_test, pruned_pred))
print(classification_report(y_test, pruned_pred))


# ---------- Plot Tree ----------
plt.figure(figsize=(18, 9))

plot_tree(
best_tree,
feature_names=X.columns,
class_names=best_tree.classes_,
filled=True
)

plt.show()


# ---------- Feature Importance ----------
importance = pd.DataFrame({
"Feature": X.columns,
"Importance": best_tree.feature_importances_
})

importance = importance.sort_values(
by="Importance",
ascending=False
)

print("\nFeature Importance")
print(importance)
