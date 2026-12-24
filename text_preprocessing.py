import pandas as pd
import re

# Load cleaned dataset
df = pd.read_csv("dataset/FakeNewsNet_cleaned.csv")

# Function to clean text
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Apply preprocessing
df["processed_title"] = df["title"].apply(clean_text)

# Save processed dataset
df.to_csv("dataset/FakeNewsNet_processed.csv", index=False)

print("TEXT PREPROCESSING COMPLETED")
print("\nOriginal Title:")
print(df["title"].iloc[0])

print("\nProcessed Title:")
print(df["processed_title"].iloc[0])

print("\nNew Columns:")
print(df.head())