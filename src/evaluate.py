import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

print("Evaluating model...")

# Load data
df = pd.read_csv("features/titanic_features.csv")
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Load model
model = joblib.load("models/titanic_model.joblib")

# Predict
y_pred = model.predict(X)

# Calculate metrics
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)

# Save metrics
os.makedirs("results", exist_ok=True)
with open("results/metrics.txt", "w") as f:
    f.write(f"Accuracy: {accuracy}\n")
    f.write(f"Precision: {precision}\n")
    f.write(f"Recall: {recall}\n")
    f.write(f"F1 Score: {f1}\n")

print("Evaluation metrics saved to results/metrics.txt")
