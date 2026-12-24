
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/FakeNewsNet.csv")

print("DATASET ANALYSIS")

# Count real and fake news
print("\nReal and Fake News Distribution:")
print(df["real"].value_counts())

# Calculate percentages
print("\nPercentage Distribution:")
print(df["real"].value_counts(normalize=True) * 100)

# Check duplicate titles
print("\nDuplicate Titles:")
print(df["title"].duplicated().sum())

# Check total records
print("\nTotal Records:")
print(len(df))

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
