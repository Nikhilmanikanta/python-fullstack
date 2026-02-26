import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# -----------------------
# Load Dataset
# -----------------------
data = pd.read_csv("diabetes.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# -----------------------
# Define Models with Pipeline (Scaling inside CV properly)
# -----------------------
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight='balanced'))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight='balanced'
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(class_weight='balanced'))
    ])
}

# -----------------------
# Stratified 5-Fold CV
# -----------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "f1": "f1"
}

for name, model in models.items():
    print(f"\n===== {name} =====")

    scores = cross_validate(model, X, y, cv=cv, scoring=scoring)

    print("Mean Accuracy:", round(scores["test_accuracy"].mean(), 3))
    print("Mean Recall (Class 1):", round(scores["test_recall"].mean(), 3))
    print("Mean F1 Score:", round(scores["test_f1"].mean(), 3))