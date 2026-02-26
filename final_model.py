import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ---------------------------
# 1. Load Data
# ---------------------------
data = pd.read_csv("diabetes.csv")

# Columns where zero is invalid
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Replace 0 with NaN
for col in cols_with_zero:
    data[col] = data[col].replace(0, np.nan)

# Fill missing values with median
for col in cols_with_zero:
    data[col]=data[col].fillna(data[col].median())

# ---------------------------
# 2. Split Features & Target
# ---------------------------
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ---------------------------
# 3. Scale Features
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 4. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------
# 5. Train SVM
# ---------------------------
model = SVC(
    kernel='rbf',
    C=0.1,
    gamma='scale',
    probability=True,
    class_weight='balanced'
)

model.fit(X_train, y_train)

# ---------------------------
# 6. Default Threshold (0.5)
# ---------------------------
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# ---------------------------
# 7. Evaluation
# ---------------------------
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))