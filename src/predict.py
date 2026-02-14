import pandas as pd
import joblib
import os

print("Generating predictions...")

# Load data
df = pd.read_csv("features/titanic_features.csv")
X = df.drop("Survived", axis=1)

# Load model
model = joblib.load("models/titanic_model.joblib")

# Predict
predictions = model.predict(X)

# Save predictions
os.makedirs("results", exist_ok=True)
output_path = "results/predictions.csv"
pd.DataFrame(predictions, columns=["Prediction"]).to_csv(output_path, index=False)

print(f"Predictions saved to {output_path}")
