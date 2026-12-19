"""Train, evaluate, and save a TF-IDF + LinearSVC sentiment classifier."""

import argparse
import json
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.joblib"
METRICS_PATH = PROJECT_ROOT / "results" / "sentiment_metrics.json"

LABEL_TEXT_MAP = {
    "negative": 0,
    "neg": 0,
    "0": 0,
    "positive": 1,
    "pos": 1,
    "1": 1,
}

SAMPLE_DATA: List[Tuple[str, int]] = [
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
    ("Can't wait to order this again, truly awesome product.", 1),
    ("Not a single flaw, everything works smoothly and reliably.", 1),
    ("Surprisingly good quality for such an affordable price.", 1),
    ("Fast setup, accurate results, and pleasant design.", 1),
    ("I am delighted with the upgrade, huge improvement over before.", 1),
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
    ("I don't like this at all, it isn't good for daily use.", 0),
    ("Won't buy from here again, delivery was horribly late.", 0),
    ("Nothing worked as promised, total disappointment.", 0),
    ("Too noisy, cheaply built, and fails constantly.", 0),
    ("Bad sound quality and uncomfortable to wear for long.", 0),
]


def preprocess_text(text: str) -> str:
    """Lowercase text, strip URLs/HTML, expand negations, and normalize whitespace."""
    if not isinstance(text, str):
        raise ValueError("Input text must be a string.")

    cleaned = text.lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\bwon't\b", "will not", cleaned)
    cleaned = re.sub(r"\bcan't\b", "cannot", cleaned)
    cleaned = re.sub(r"n't\b", " not", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _normalize_label(raw_label) -> int:
    """Map numeric or string sentiment labels to 0 (negative) or 1 (positive)."""
    key = str(raw_label).strip().lower()
    if key in LABEL_TEXT_MAP:
        return LABEL_TEXT_MAP[key]
    raise ValueError(f"Unsupported sentiment label: {raw_label!r}. Expected 0/1 or negative/positive.")


def load_dataset(
    csv_path: Optional[Path] = None,
    text_col: str = "text",
    label_col: str = "label",
) -> Tuple[List[str], List[int]]:
    """Load labeled sentiment data from a CSV file or fall back to starter samples."""
    if csv_path is not None:
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if text_col not in df.columns or label_col not in df.columns:
            raise ValueError(
                f"CSV must contain '{text_col}' and '{label_col}' columns. Found: {list(df.columns)}"
            )
        df = df[[text_col, label_col]].dropna()
        raw_pairs = list(zip(df[text_col].astype(str), df[label_col]))
    else:
        raw_pairs = SAMPLE_DATA

    texts: List[str] = []
    labels: List[int] = []
    idx = 0
    while idx < len(raw_pairs):
        raw_text, raw_label = raw_pairs[idx]
        cleaned = preprocess_text(str(raw_text))
        if cleaned:
            texts.append(cleaned)
            labels.append(_normalize_label(raw_label))
        idx += 1

    if len(set(labels)) < 2:
        raise ValueError("Dataset must contain at least two sentiment classes.")

    return texts, labels


def train_and_save_model(
    csv_path: Optional[Path] = None,
    text_col: str = "text",
    label_col: str = "label",
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
    metrics_path: Path = METRICS_PATH,
) -> Tuple[LinearSVC, TfidfVectorizer]:
    """Evaluate on a holdout split, refit on full data, and save model artifacts."""
    texts, labels = load_dataset(csv_path=csv_path, text_col=text_col, label_col=label_col)

    # Holdout evaluation when each class has enough samples to stratify
    class_counts = pd.Series(labels).value_counts()
    if int(class_counts.min()) >= 2 and len(labels) >= 8:
        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=0.25,
            stratify=labels,
            random_state=42,
        )
        eval_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        X_train_vec = eval_vectorizer.fit_transform(X_train)
        X_test_vec = eval_vectorizer.transform(X_test)

        eval_model = LinearSVC(C=1.0, random_state=42, max_iter=2000)
        eval_model.fit(X_train_vec, y_train)
        y_pred = eval_model.predict(X_test_vec)

        accuracy = round(float(accuracy_score(y_test, y_pred)), 4)
        report_dict = classification_report(
            y_test,
            y_pred,
            target_names=["negative", "positive"],
            output_dict=True,
            zero_division=0,
        )
        metrics_payload = {
            "total_samples": len(labels),
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "accuracy": accuracy,
            "classification_report": report_dict,
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        logger.info("Holdout accuracy: %.4f (saved metrics to %s)", accuracy, metrics_path)

    # Refit final artifacts on all available labeled data
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_full = vectorizer.fit_transform(texts)

    model = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    model.fit(X_full, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    logger.info("Saved LinearSVC model to: %s", model_path)
    logger.info("Saved TF-IDF vectorizer to: %s", vectorizer_path)
    return model, vectorizer


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for training on a custom CSV dataset."""
    parser = argparse.ArgumentParser(description="Train TF-IDF + LinearSVC sentiment classifier.")
    parser.add_argument("--data", type=Path, default=None, help="Optional path to labeled CSV.")
    parser.add_argument("--text-col", type=str, default="text", help="Text column name in CSV.")
    parser.add_argument("--label-col", type=str, default="label", help="Label column name in CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        train_and_save_model(
            csv_path=args.data,
            text_col=args.text_col,
            label_col=args.label_col,
        )
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        raise
