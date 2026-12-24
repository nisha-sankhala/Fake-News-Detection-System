
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/FakeNewsNet.csv")

print("DATA CLEANING STARTED")

print("\nOriginal dataset shape:")
print(df.shape)

# Find titles having conflicting labels
label_counts = df.groupby("title")["real"].nunique()

conflicting_titles = label_counts[label_counts > 1].index

print("\nConflicting titles:")
print(len(conflicting_titles))

# Remove all records with conflicting titles
df_cleaned = df[
    ~df["title"].isin(conflicting_titles)
].copy()

print("\nShape after removing conflicting titles:")
print(df_cleaned.shape)

# Remove duplicate titles, keeping the first occurrence
df_cleaned = df_cleaned.drop_duplicates(
    subset="title",
    keep="first"
)

print("\nShape after removing duplicate titles:")
print(df_cleaned.shape)

# Check missing values
print("\nMissing values after cleaning:")
print(df_cleaned.isnull().sum())

# Save cleaned dataset
df_cleaned.to_csv(
    "dataset/FakeNewsNet_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
