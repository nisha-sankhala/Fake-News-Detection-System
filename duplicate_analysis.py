
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/FakeNewsNet.csv")

# Find duplicate titles
duplicates = df[df.duplicated(subset="title", keep=False)]

print("DUPLICATE ANALYSIS")

print("\nTotal duplicate rows:")
print(len(duplicates))

# Check duplicate titles with different labels
label_counts = duplicates.groupby("title")["real"].nunique()

conflicting_titles = label_counts[label_counts > 1]

print("\nTitles with conflicting labels:")
print(len(conflicting_titles))

# Display examples
print("\nSample duplicate records:")
print(duplicates[["title", "real"]].head(10))

print("\nConflicting title examples:")
print(
    duplicates[
        duplicates["title"].isin(conflicting_titles.index)
    ][["title", "real"]].head(10)
)
