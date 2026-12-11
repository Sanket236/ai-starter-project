"""Hyperparameter tuning pipeline using GridSearchCV and StratifiedKFold."""

import json
from pathlib import Path
import joblib
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RESULTS_JSON = Path("results/best_params.json")
MODEL_PATH = Path("models/best_model.joblib")


def run_tuning(X, y):
    """Run 5-fold GridSearchCV on a scaled LogisticRegression pipeline."""
    # Build pipeline with scaling and logistic regression
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )

    # Define hyperparameter grid
    param_grid = {
        "logisticregression__C": [0.01, 0.1, 1, 10],
    }

    # Use stratified 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
    )
    search.fit(X, y)
    return search


def main() -> None:
    """Load dataset, tune hyperparameters, save JSON results, and persist best model."""
    dataset = load_wine()
    X, y = dataset.data, dataset.target

    search = run_tuning(X, y)

    # Save best parameters and score to JSON
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    output_data = {
        "best_score": round(float(search.best_score_), 4),
        "best_params": search.best_params_,
    }
    RESULTS_JSON.write_text(json.dumps(output_data, indent=2), encoding="utf-8")

    # Save the best tuned model using joblib
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)

    print("Best params:", search.best_params_)
    print("Best score:", round(float(search.best_score_), 4))


if __name__ == "__main__":
    main()
