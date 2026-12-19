"""Flask REST API wrapping a LinearSVC + TF-IDF sentiment classifier."""

import math
import os
from pathlib import Path
import re
from typing import Tuple
from flask import Flask, jsonify, request
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

MODEL_PATH = Path("models/sentiment_model.joblib")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.joblib")
LABEL_MAP = {0: "negative", 1: "positive"}

FALLBACK_DATA = [
    ("I absolutely loved this movie, it was fantastic and uplifting!", 1),
    ("This product works wonderfully and exceeded all my expectations.", 1),
    ("Great service, friendly staff, and very fast delivery.", 1),
    ("Amazing quality and totally worth the price.", 1),
    ("Best experience I have had all year, highly recommend it.", 1),
    ("The interface is clean, intuitive, and super easy to use.", 1),
    ("Very happy with this purchase, would definitely buy again.", 1),
    ("Excellent value for money and fast shipping.", 1),
    ("This was terrible, a complete waste of time and money.", 0),
    ("Very disappointed with the quality, it broke after one day.", 0),
    ("Awful customer service, nobody responded to my complaint.", 0),
    ("I hated this movie, the plot was boring and predictable.", 0),
    ("Worst experience ever, I would not recommend this to anyone.", 0),
    ("Slow performance, constant crashes, and frustrating bugs.", 0),
    ("Overpriced and completely underwhelming in every way.", 0),
    ("Stopped working after a week, terrible reliability.", 0),
]


def preprocess_text(text: str) -> str:
    """Clean raw input text by lowercasing and removing URLs and symbols."""
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text.lower())
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _create_fallback_artifacts() -> None:
    """Train and save starter artifacts if .joblib files are missing on startup."""
    texts = []
    labels = []
    idx = 0
    while idx < len(FALLBACK_DATA):
        raw_text, label = FALLBACK_DATA[idx]
        texts.append(preprocess_text(raw_text))
        labels.append(label)
        idx += 1

    starter_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_features = starter_vectorizer.fit_transform(texts)

    starter_model = LinearSVC(C=1.0, random_state=42)
    starter_model.fit(X_features, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(starter_model, MODEL_PATH)
    joblib.dump(starter_vectorizer, VECTORIZER_PATH)


def load_artifacts() -> Tuple[LinearSVC, TfidfVectorizer]:
    """Load the trained LinearSVC model and TF-IDF vectorizer at startup."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        _create_fallback_artifacts()

    loaded_model = joblib.load(MODEL_PATH)
    loaded_vectorizer = joblib.load(VECTORIZER_PATH)
    return loaded_model, loaded_vectorizer


def compute_confidence(
    clf: LinearSVC,
    features,
    predicted_raw,
) -> float:
    """Convert LinearSVC decision_function output into a [0, 1] confidence score."""
    raw_scores = clf.decision_function(features)
    classes = list(clf.classes_)

    # Binary LinearSVC returns a 1D margin for classes[1]
    if np.ndim(raw_scores) == 1:
        margin = float(raw_scores[0])
        clamped = max(min(margin, 50.0), -50.0)
        prob_positive = 1.0 / (1.0 + math.exp(-clamped))
        if len(classes) >= 2 and predicted_raw == classes[1]:
            return round(prob_positive, 4)
        return round(1.0 - prob_positive, 4)

    # Multiclass LinearSVC returns one decision margin per class
    scores_1d = np.asarray(raw_scores[0], dtype="float64")
    shifted = scores_1d - float(np.max(scores_1d))
    exp_vals = np.exp(shifted)
    probs = exp_vals / float(np.sum(exp_vals))

    class_index = classes.index(predicted_raw) if predicted_raw in classes else 0
    return round(float(probs[class_index]), 4)


# Step 1 & Step 2: Create Flask app and load model + vectorizer once at startup
app = Flask(__name__)
model, vectorizer = load_artifacts()


@app.route("/health", methods=["GET"])
def health_check():
    """Return service health status and confirm artifacts are loaded."""
    return jsonify({"status": "ok", "model_loaded": model is not None}), 200


@app.route("/predict", methods=["POST"])
def predict_sentiment():
    """Accept raw JSON text, preprocess it, predict sentiment, and return confidence."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return jsonify({"error": "Request JSON must include a 'text' field."}), 400

    raw_text = payload["text"]
    if not isinstance(raw_text, str) or not raw_text.strip():
        return jsonify({"error": "'text' must be a non-empty string."}), 400

    # Step 3: Preprocess incoming text and compute prediction
    cleaned_text = preprocess_text(raw_text)
    if not cleaned_text:
        return jsonify({"error": "Input text contains no valid alphabetic words."}), 400

    try:
        features = vectorizer.transform([cleaned_text])
        predicted_raw = model.predict(features)[0]
        label = LABEL_MAP.get(predicted_raw, str(predicted_raw))
        confidence = compute_confidence(model, features, predicted_raw)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    # Step 4: Return JSON with label and confidence score
    return jsonify(
        {
            "text": raw_text,
            "cleaned_text": cleaned_text,
            "label": label,
            "confidence": confidence,
        }
    ), 200


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug_mode)
