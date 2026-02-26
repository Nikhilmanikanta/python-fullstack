import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------
# 1. Load Data
# ---------------------------
data = pd.read_csv("diabetes.csv")

# Handle medically invalid zeros
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols_with_zero:
    data[col] = data[col].replace(0, np.nan)
    data[col] = data[col].fillna(data[col].median())

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ---------------------------
# 2. Scale Features
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 3. Train Final SVM Model
# ---------------------------
model = SVC(
    kernel='rbf',
    C=0.1,
    gamma='scale',
    probability=True,
    class_weight='balanced'
)

model.fit(X_scaled, y)

# ---------------------------
# 4. Save Model & Scaler
# ---------------------------
joblib.dump(model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully.")