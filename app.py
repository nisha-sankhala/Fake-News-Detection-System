from flask import Flask, render_template, request
import joblib
import re
import os

# Project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Initialize Flask
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load trained SVM model and TF-IDF vectorizer
model = joblib.load(os.path.join(BASE_DIR, "models", "svm_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl"))


# Text cleaning function (must be identical to the one used in training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def predict_news(headline):
    cleaned = clean_text(headline)
    features = vectorizer.transform([cleaned])

    # If none of the words are known to the model, don't guess
    if features.nnz == 0:
        return "UNCERTAIN (no known words in this headline)", None

    score = model.decision_function(features)[0]
    label = model.predict(features)[0]

    print("\n========== PREDICTION DEBUG ==========")
    print("Entered headline:", headline)
    print("Cleaned headline:", cleaned)
    print("Known features:", features.nnz)
    print("SVM decision score:", round(float(score), 4))
    print("Predicted label:", label)
    print("======================================")

    # Label 1 = REAL, label 0 = FAKE (as used in training)
    if label == 1:
        return "REAL NEWS", score
    return "FAKE NEWS", score


# Home page
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    news_title = ""
    score = None

    if request.method == "POST":
        news_title = request.form.get("news", "")

        if news_title.strip():
            prediction, score = predict_news(news_title)

    return render_template(
        "index.html",
        prediction=prediction,
        news_title=news_title
    )


# Run Flask application
if __name__ == "__main__":
    print("Project folder:", BASE_DIR)
    print("Model loaded successfully!")
    print("Vectorizer loaded successfully!")
    app.run(debug=True)