
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)

# Load test data
X_train, X_test, y_train, y_test = joblib.load(
    "models/feature_data.pkl"
)

# Load trained models
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
knn = joblib.load("models/knn_model.pkl")
svm = joblib.load("models/svm_model.pkl")

# Make predictions
knn_predictions = knn.predict(X_test)
svm_predictions = svm.predict(X_test)

# Calculate evaluation metrics
models = {
    "KNN": (knn, knn_predictions),
    "SVM": (svm, svm_predictions)
}

for name, (model, predictions) in models.items():

    print(f"\n========== {name} EVALUATION ==========")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1 Score:", f1_score(y_test, predictions))

    if name == "KNN":
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

    print("ROC-AUC:", roc_auc_score(y_test, scores))

    # Confusion matrix graph
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Fake News", "Real News"],
        cmap="Blues"
    )

    plt.title(f"{name} Confusion Matrix")
    plt.savefig(f"graphs/{name.lower()}_confusion_matrix.png")
    plt.close()
print("\nActual test label distribution:")
print(y_test.value_counts())

print("\nSVM predicted label distribution:")
print(pd.Series(svm_predictions).value_counts())

print("\nMODEL EVALUATION COMPLETED!")
print("Confusion matrix graphs saved in graphs folder.")
# TEST MODEL USING ACTUAL FAKE NEWS FROM DATASET

print("\n========== FAKE NEWS TEST ==========")

df = pd.read_csv("dataset/FakeNewsNet_processed.csv")

fake_samples = df[df["real"] == 0].sample(
    n=5,
    random_state=42
)

sample_texts = fake_samples["processed_title"].astype(str)

sample_features = vectorizer.transform(sample_texts)

sample_predictions = svm.predict(sample_features)

for title, actual, predicted in zip(
    sample_texts,
    fake_samples["real"],
    sample_predictions
):
    print("\nHeadline:", title)
    print("Actual:", actual)
    print("Predicted:", predicted)
