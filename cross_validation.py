
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

# Load training data
X_train, X_test, y_train, y_test = joblib.load(
    "models/feature_data.pkl"
)

# Create SVM model
svm = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

# 5-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    svm,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("5-FOLD CROSS VALIDATION RESULTS")
print("--------------------------------")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i} ROC-AUC: {score:.4f}")

print("\nAverage ROC-AUC:", scores.mean())
print("Standard Deviation:", scores.std())

print("\nCROSS VALIDATION COMPLETED!")
