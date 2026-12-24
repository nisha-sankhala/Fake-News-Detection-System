
from flask import Flask, render_template, request
import joblib
import re
import os

# Get the project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set templates and static folder locations
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load trained model and vectorizer
model = joblib.load(os.path.join(BASE_DIR, "models", "svm_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl"))

# Clean news headline
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    news_title = ""

    if request.method == "POST":

        news_title = request.form.get("news", "")

        if news_title.strip():

            cleaned_title = clean_text(news_title)

            transformed_text = vectorizer.transform([cleaned_title])

            result = model.predict(transformed_text)[0]

            if result == 1:
                prediction = "REAL NEWS"
            else:
                prediction = "FAKE NEWS"

    return render_template(
        "index.html",
        prediction=prediction,
        news_title=news_title
    )

# Run application
if __name__ == "__main__":
    print("Project folder:", BASE_DIR)
    print("Templates folder:", app.template_folder)
    print("Static folder:", app.static_folder)
    print("Template files:", os.listdir(app.template_folder))
    print("Template exists:", os.path.isfile(
        os.path.join(app.template_folder, "index.html")
    ))

    app.run(debug=True)
