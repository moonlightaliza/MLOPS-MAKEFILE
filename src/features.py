import pandas as pd
import os

print("Creating features...")

input_path = "data/processed/processed.csv"
df = pd.read_csv(input_path)

# Create FamilySize feature
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Select relevant features
features = [
    "Pclass", "Sex", "Age", "Fare",
    "FamilySize", "Embarked_Q", "Embarked_S",
    "Survived"
]

df = df[features]

# Save features
os.makedirs("features", exist_ok=True)
output_path = "features/titanic_features.csv"
df.to_csv(output_path, index=False)

print(f"Features saved to {output_path}")
