
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Load processed dataset
df = pd.read_csv("dataset/FakeNewsNet_processed.csv")

# Remove rows with missing headlines or labels
df = df.dropna(subset=["processed_title", "real"]).copy()

# Remove empty headlines
df = df[df["processed_title"].str.strip() != ""]

# Separate headlines and labels
X = df["processed_title"].astype(str)
y = df["real"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF feature extraction
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.8,
    stop_words="english"
)

# Fit on training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data
X_test_tfidf = vectorizer.transform(X_test)

# Save feature data
joblib.dump(
    (X_train_tfidf, X_test_tfidf, y_train, y_test),
    "models/feature_data.pkl"
)

joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("FEATURE EXTRACTION COMPLETED")
print("Remaining dataset rows:", len(df))
print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)
print("Number of features:", len(vectorizer.get_feature_names_out()))
