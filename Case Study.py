# Part 2: Case Study - Predicting Patient Readmission Risk
# Dataset: Hypothetical hospital patient data

# 1. Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score

# 2. Hypothetical Dataset
# Creating a small sample dataset
data = {
    "age": [45, 62, 30, 51, 77, 40, 36, 59, 68, 49],
    "gender": ["F", "M", "M", "F", "F", "M", "F", "M", "F", "M"],
    "num_previous_admissions": [1, 3, 0, 2, 4, 0, 1, 3, 2, 1],
    "comorbidities": [2, 5, 1, 3, 6, 0, 2, 4, 5, 2],
    "discharge_disposition": ["Home", "Home", "Home", "Nursing", "Home", "Home", "Home", "Nursing", "Home", "Home"],
    "readmitted_30days": [0, 1, 0, 1, 1, 0, 0, 1, 1, 0]  # target variable
}

df = pd.DataFrame(data)
print("Sample dataset:\n", df.head())

# 3. Preprocessing Pipeline
# 3.1 Handle categorical variables
categorical_cols = ["gender", "discharge_disposition"]
encoder = OneHotEncoder(sparse=False)
encoded_cat = encoder.fit_transform(df[categorical_cols])

# Convert encoded columns to DataFrame
encoded_df = pd.DataFrame(encoded_cat, columns=encoder.get_feature_names_out(categorical_cols))

# Drop original categorical columns and merge encoded
df = df.drop(columns=categorical_cols)
df = pd.concat([df, encoded_df], axis=1)

# 3.2 Feature scaling
features = df.drop(columns=["readmitted_30days"])
target = df["readmitted_30days"]

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# 3.3 Split into training, validation, test sets
X_train, X_temp, y_train, y_temp = train_test_split(features_scaled, target, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print("\nShapes -> Train:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)
# 4. Model Development
# Using Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
rf_model.fit(X_train, y_train)

# 5. Evaluation
# Predict on validation and test sets
y_val_pred = rf_model.predict(X_val)
y_test_pred = rf_model.predict(X_test)

# Confusion matrix (validation)
print("\nConfusion Matrix (Validation):")
print(confusion_matrix(y_val, y_val_pred))

# Precision & Recall (validation)
print("\nPrecision (Validation):", precision_score(y_val, y_val_pred))
print("Recall (Validation):", recall_score(y_val, y_val_pred))

# Classification report (test)
print("\nClassification Report (Test):")
print(classification_report(y_test, y_test_pred, target_names=["Not Readmitted", "Readmitted"]))
