import pandas as pd
import os

print("Preprocessing data...")

# Load raw dataset
input_path = "data/raw/titanic.csv"
df = pd.read_csv(input_path)

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])


# Drop Cabin (too many missing values)
df.drop(columns=["Cabin"], inplace=True)

# Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

# Save processed data
os.makedirs("data/processed", exist_ok=True)
output_path = "data/processed/processed.csv"
df.to_csv(output_path, index=False)

print(f"Processed data saved to {output_path}")
