import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression

# Load dataset
heart_data = pd.read_csv("dataset.csv")

# Encode categorical columns automatically
categorical_cols = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "rest_ecg",
    "exercise_induced_angina",
    "slope",
    "vessels_colored_by_flourosopy",
    "thalassemia"
]

for col in categorical_cols:
    heart_data[col] = heart_data[col].astype("category").cat.codes

# Split features & target
X = heart_data.drop(columns="target")
y = heart_data["target"]

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model
with open("heart_disease_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save column order (VERY IMPORTANT for server)
with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

print("✅ Model trained successfully with no NaN issues")
