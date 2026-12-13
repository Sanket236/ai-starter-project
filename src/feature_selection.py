"""Feature selection pipeline using SelectKBest and mutual information."""

from pathlib import Path
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.feature_selection import SelectKBest, mutual_info_classif

OUTPUT_CSV = Path("data/selected_features.csv")


def select_top_features(X: pd.DataFrame, y, k: int = 8) -> pd.DataFrame:
    """Rank features with mutual_info_classif and return the top k columns."""
    if X.empty:
        raise ValueError("Input feature DataFrame is empty.")
    if k <= 0 or k > X.shape[1]:
        raise ValueError(f"k must be between 1 and {X.shape[1]}, got {k}.")

    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    selector.fit(X, y)
    selected_cols = X.columns[selector.get_support()]
    return X[selected_cols]


def main() -> None:
    """Load dataset, run feature selection, and save output to CSV."""
    try:
        dataset = load_wine(as_frame=True)
        selected_df = select_top_features(dataset.data, dataset.target, k=8)
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        selected_df.to_csv(OUTPUT_CSV, index=False)
    except Exception as exc:
        raise RuntimeError(f"Feature selection failed: {exc}") from exc

    print(f"Saved {selected_df.shape[1]} selected features to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
