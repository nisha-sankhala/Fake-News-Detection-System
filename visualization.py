
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/FakeNewsNet_cleaned.csv")

# Convert labels into readable names
df["News_Type"] = df["real"].map({
    1: "Real News",
    0: "Fake News"
})

# --------------------------------
# GRAPH 1: Real vs Fake News
# --------------------------------

news_counts = df["News_Type"].value_counts()

plt.figure(figsize=(8, 5))
news_counts.plot(kind="bar")

plt.title("Real vs Fake News Distribution")
plt.xlabel("News Category")
plt.ylabel("Number of News Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("graphs/news_distribution.png")
plt.show()


# --------------------------------
# GRAPH 2: Missing Values
# --------------------------------

missing_values = df.isnull().sum()

missing_values = missing_values[missing_values > 0]

plt.figure(figsize=(8, 5))
missing_values.plot(kind="bar")

plt.title("Missing Values Analysis")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("graphs/missing_values.png")
plt.show()


# --------------------------------
# GRAPH 3: News Percentage
# --------------------------------

percentages = df["News_Type"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 7))
plt.pie(
    percentages,
    labels=percentages.index,
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Real vs Fake News Percentage")
plt.tight_layout()

plt.savefig("graphs/news_percentage.png")
plt.show()


print("All graphs created successfully!")
