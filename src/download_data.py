import os
import pandas as pd

# Create directory if it doesn't exist
os.makedirs("data/raw", exist_ok=True)

# Download Titanic dataset
print("Downloading Titanic dataset...")
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

# Save dataset
output_path = "data/raw/titanic.csv"
df.to_csv(output_path, index=False)

print(f"Dataset saved to {output_path}")
