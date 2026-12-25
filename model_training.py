import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load feature data
X_train, X_test, y_train, y_test = joblib.load("models/feature_data.pkl")

# ---------------- KNN MODEL ----------------

print("\n========== KNN MODEL ==========")

knn = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    metric="cosine",
    algorithm="brute"
)

knn.fit(X_train, y_train)
knn_predictions = knn.predict(X_test)

print("KNN Accuracy:", accuracy_score(y_test, knn_predictions))
print("\nKNN Classification Report:")
print(classification_report(y_test, knn_predictions))
print("KNN Confusion Matrix:")
print(confusion_matrix(y_test, knn_predictions))

# ---------------- SVM MODEL ----------------

print("\n========== SVM MODEL ==========")

# class_weight="balanced" corrects the real/fake imbalance
svm = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42,
    class_weight="balanced"
)

svm.fit(X_train, y_train)
svm_predictions = svm.predict(X_test)

print("SVM Accuracy:", accuracy_score(y_test, svm_predictions))
print("\nSVM Classification Report:")
print(classification_report(y_test, svm_predictions))
print("SVM Confusion Matrix:")
print(confusion_matrix(y_test, svm_predictions))

# Save trained models
joblib.dump(knn, "models/knn_model.pkl")
joblib.dump(svm, "models/svm_model.pkl")

print("\nBOTH MODELS TRAINED AND SAVED SUCCESSFULLY!")