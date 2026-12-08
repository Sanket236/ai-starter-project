"""Reusable data preprocessing pipeline using custom scikit-learn Transformers."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from ingest_data import DEFAULT_URL, RAW_DIR, download_if_missing


class MedianImputer(BaseEstimator, TransformerMixin):
    """Impute missing numeric values using column medians learned during fit."""

    def fit(self, X: pd.DataFrame, y=None):
        """Compute median for each numeric column."""
        df = pd.DataFrame(X)
        self.medians_ = df.median(numeric_only=True)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace missing values with learned column medians."""
        df = pd.DataFrame(X).copy()
        return df.fillna(self.medians_)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric outliers using Interquartile Range (IQR) bounds."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X: pd.DataFrame, y=None):
        """Learn lower and upper IQR clipping bounds for each column."""
        df = pd.DataFrame(X)
        q1 = df.quantile(0.25)
        q3 = df.quantile(0.75)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clip values outside learned IQR bounds."""
        df = pd.DataFrame(X).copy()
        return df.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)


def build_preprocessing_pipeline(iqr_factor: float = 1.5) -> Pipeline:
    """Create a scikit-learn Pipeline combining imputation and outlier clipping."""
    return Pipeline(
        steps=[
            ("imputer", MedianImputer()),
            ("outlier_clipper", IQRClipper(factor=iqr_factor)),
        ]
    )


def save_pipeline(pipeline: Pipeline, output_path: Path) -> None:
    """Persist a fitted preprocessing pipeline to disk using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)


def main() -> None:
    """Load dataset, fit preprocessing pipeline, and save artifact with joblib."""
    raw_file = RAW_DIR / "winequality-red.csv"
    download_if_missing(DEFAULT_URL, raw_file)

    df = pd.read_csv(raw_file, sep=";")
    features = df.drop(columns=["quality"], errors="ignore")

    pipeline = build_preprocessing_pipeline(iqr_factor=1.5)
    transformed = pipeline.fit_transform(features)

    artifact_path = Path("models/preprocessing_pipeline.joblib")
    save_pipeline(pipeline, artifact_path)
    print(f"Transformed shape: {transformed.shape}")
    print(f"Saved fitted pipeline to: {artifact_path}")


if __name__ == "__main__":
    main()
