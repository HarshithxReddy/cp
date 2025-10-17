from flask import Flask, render_template, request
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import xgboost as xgb

app = Flask(__name__)

# === Load model & embedder ===
model = xgb.XGBRegressor()
model.load_model("xgb_model.json")

embedder = SentenceTransformer("allenai-specter")

# === Load TF-IDF vectorizer ===
tfidf = joblib.load("tfidf.pkl")  # Make sure you save this too (see below)

@app.route("/", methods=["GET", "POST"])
def predict():
    prediction = None

    if request.method == "POST":
        title = request.form["title"]
        abstract = request.form["abstract"]
        year = int(request.form["year"])

        # Build input
        full_text = title + " " + abstract
        embedding = embedder.encode(full_text).reshape(1, -1)
        tfidf_vec = tfidf.transform([full_text])
        abstract_len = np.array([[len(abstract)]])
        year_arr = np.array([[year]])

        # Combine all
        final_input = hstack([
            tfidf_vec,
            csr_matrix(embedding),
            csr_matrix(year_arr),
            csr_matrix(abstract_len)
        ])

        # Predict
        log_pred = model.predict(final_input.toarray())[0]
        predicted_citations = int(np.expm1(log_pred))
        prediction = f"📚 Predicted Citation Count (by 2025): {predicted_citations}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

