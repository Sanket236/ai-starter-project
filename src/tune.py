"""Automated hyperparameter tuning pipeline using GridSearchCV and joblib."""

import json
from pathlib import Path
import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

PARAMS_JSON_PATH = Path("results/best_params.json")
MODEL_ARTIFACT_PATH = Path("models/best_model.joblib")


def create_tuning_search(cv_splits: int = 5) -> GridSearchCV:
    """Wrap the estimator and parameter grid inside a 5-fold GridSearchCV object."""
    model = RandomForestClassifier(random_state=42)
    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    return GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )


def save_tuning_results(
    search: GridSearchCV,
    json_path: Path = PARAMS_JSON_PATH,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> None:
    """Save best parameters and score to JSON, and persist the best model with joblib."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "best_score": round(float(search.best_score_), 4),
        "best_params": search.best_params_,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    joblib.dump(search.best_estimator_, model_path)


def main() -> None:
    """Run hyperparameter tuning and export JSON results and fitted model."""
    dataset = load_wine()
    X, y = dataset.data, dataset.target

    search = create_tuning_search(cv_splits=5)
    search.fit(X, y)
    save_tuning_results(search)

    print("Best Score:", round(float(search.best_score_), 4))
    print("Best Params:", search.best_params_)
    print(f"Saved JSON to {PARAMS_JSON_PATH} and model to {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
