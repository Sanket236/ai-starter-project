"""Model benchmarking script evaluating multiple classifiers via cross-validation."""

from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RESULTS_FILE = Path("results/benchmark.csv")


def get_models() -> dict:
    """Define the classification models to benchmark."""
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
        "KNeighborsClassifier": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
    }


def evaluate_models(X, y, cv_splits: int = 5) -> pd.DataFrame:
    """Run cross-validation for each model and return metrics in a DataFrame."""
    models = get_models()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_macro",
        "recall": "recall_macro",
    }

    records = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
        records.append(
            {
                "model": name,
                "accuracy": round(float(scores["test_accuracy"].mean()), 4),
                "precision": round(float(scores["test_precision"].mean()), 4),
                "recall": round(float(scores["test_recall"].mean()), 4),
            }
        )

    return pd.DataFrame(records)


def save_benchmark_results(df: pd.DataFrame, output_path: Path = RESULTS_FILE) -> None:
    """Save the benchmarking DataFrame to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    """Load dataset, run model benchmarking, and save results to CSV."""
    dataset = load_wine(as_frame=True)
    X = dataset.data
    y = dataset.target

    results_df = evaluate_models(X, y, cv_splits=5)
    save_benchmark_results(results_df, RESULTS_FILE)
    print(results_df.to_string(index=False))
    print(f"Saved results to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
