"""Train a TF-IDF + LinearSVC sentiment classifier and save artifacts."""

from pathlib import Path
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

MODEL_PATH = Path("models/sentiment_model.joblib")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.joblib")

SAMPLE_DATA = [
    ("I absolutely loved this movie, it was fantastic and uplifting!", 1),
    ("This product works wonderfully and exceeded all my expectations.", 1),
    ("Great service, friendly staff, and very fast delivery.", 1),
    ("Amazing quality and totally worth the price.", 1),
    ("Best experience I have had all year, highly recommend it.", 1),
    ("The interface is clean, intuitive, and super easy to use.", 1),
    ("Brilliant performance and smooth execution from start to finish.", 1),
    ("Very happy with this purchase, would definitely buy again.", 1),
    ("Super helpful support team that solved my issue quickly.", 1),
    ("I enjoyed every moment of this show, great acting and story.", 1),
    ("Impressive build quality and reliable battery life.", 1),
    ("Excellent value for money and fast shipping.", 1),
    ("Wonderful atmosphere and delicious food, loved visiting.", 1),
    ("This app saves me so much time every single day.", 1),
    ("Outstanding results and crystal clear instructions.", 1),
    ("This was terrible, a complete waste of time and money.", 0),
    ("Very disappointed with the quality, it broke after one day.", 0),
    ("Awful customer service, nobody responded to my complaint.", 0),
    ("The product arrived damaged and works poorly.", 0),
    ("I hated this movie, the plot was boring and predictable.", 0),
    ("Worst experience ever, I would not recommend this to anyone.", 0),
    ("Slow performance, constant crashes, and frustrating bugs.", 0),
    ("Overpriced and completely underwhelming in every way.", 0),
    ("Extremely rude staff and long waiting times.", 0),
    ("Poorly designed interface that is confusing to navigate.", 0),
    ("Stopped working after a week, terrible reliability.", 0),
    ("Not worth the cost, very cheap materials used.", 0),
    ("Disgusting taste and cold food when it finally arrived.", 0),
    ("Misleading description and horrible return policy.", 0),
    ("Frustrating setup process and useless documentation.", 0),
]


def preprocess_text(text: str) -> str:
    """Lowercase text, strip URLs and non-letter characters, and collapse spaces."""
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text.lower())
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def train_and_save_model() -> tuple:
    """Train TF-IDF vectorizer and LinearSVC model, then persist them with joblib."""
    texts = []
    labels = []
    idx = 0
    while idx < len(SAMPLE_DATA):
        raw_text, label = SAMPLE_DATA[idx]
        texts.append(preprocess_text(raw_text))
        labels.append(label)
        idx += 1

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_features = vectorizer.fit_transform(texts)

    model = LinearSVC(C=1.0, random_state=42)
    model.fit(X_features, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Saved LinearSVC model to: {MODEL_PATH}")
    print(f"Saved TF-IDF vectorizer to: {VECTORIZER_PATH}")
    return model, vectorizer


if __name__ == "__main__":
    train_and_save_model()
