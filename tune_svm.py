import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# -----------------------
# Load Dataset
# -----------------------
data = pd.read_csv("diabetes.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# -----------------------
# Create Pipeline
# -----------------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(class_weight='balanced'))
])

# -----------------------
# Parameter Grid
# -----------------------
param_grid = {
    "svm__C": [0.1, 1, 10, 50],
    "svm__kernel": ["linear", "rbf"],
    "svm__gamma": ["scale", 0.1, 0.01]
}

# -----------------------
# Stratified 5-Fold CV
# -----------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# -----------------------
# GridSearch (Optimize Recall)
# -----------------------
grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="recall",   # IMPORTANT: optimize diabetic recall
    n_jobs=-1
)

grid.fit(X, y)

# -----------------------
# Results
# -----------------------
print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross-Validation Recall:")
print(round(grid.best_score_, 3))

# Evaluate F1 as well
best_model = grid.best_estimator_