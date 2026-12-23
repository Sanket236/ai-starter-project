"""Generate SHAP TreeExplainer values, JSON metrics, bar plot PNG, and HTML report."""

import base64
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sklearn.datasets import load_wine
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
TREE_FALLBACK_PATH = PROJECT_ROOT / "models" / "shap_tree_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "winequality-red.csv"
TEMPLATE_DIR = PROJECT_ROOT / "templates"
TEMPLATE_NAME = "shap_report.html"
PLOT_PATH = PROJECT_ROOT / "results" / "shap_summary_bar.png"
JSON_PATH = PROJECT_ROOT / "results" / "shap_report.json"
REPORT_PATH = PROJECT_ROOT / "results" / "shap_report.html"

TREE_MODELS = (
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    DecisionTreeClassifier,
)


def _load_dataset() -> Tuple[pd.DataFrame, pd.Series, str]:
    """Load Wine Quality CSV (binary target) or fall back to sklearn wine dataset."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, sep=";")
        if df.shape[1] == 1:
            df = pd.read_csv(DATA_PATH)
        if "quality" in df.columns:
            X = df.drop(columns=["quality"]).select_dtypes(include="number")
            y = (df["quality"] >= 6).astype(int)
            valid = X.notna().all(axis=1) & y.notna()
            return X.loc[valid], y.loc[valid], "data/raw/winequality-red.csv"

    bundle = load_wine(as_frame=True)
    X_fb = bundle.data.copy()
    # Binary target keeps GradientBoostingClassifier compatible with TreeExplainer
    y_fb = (bundle.target >= 1).astype(int)
    return X_fb, y_fb, "sklearn.datasets.load_wine (binary fallback)"


def load_tree_model_and_data() -> Tuple[Any, pd.DataFrame, str, str]:
    """Load a tree model from models/best_model.joblib or train a GradientBoostingClassifier."""
    X, y, dataset_source = _load_dataset()
    stratify = y if int(y.value_counts().min()) >= 2 else None
    X_train, X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    tree_model = None
    model_source = ""
    X_eval = X_test.copy()

    if MODEL_PATH.exists():
        loaded = joblib.load(MODEL_PATH)
        preprocessor = None
        estimator = loaded
        if isinstance(loaded, Pipeline):
            estimator = loaded.steps[-1][1]
            if len(loaded.steps) > 1:
                preprocessor = loaded[:-1]

        if isinstance(estimator, TREE_MODELS):
            expected_cols = getattr(loaded, "feature_names_in_", None)
            if expected_cols is None:
                expected_cols = getattr(estimator, "feature_names_in_", None)

            if expected_cols is None or all(c in X_test.columns for c in expected_cols):
                if expected_cols is not None:
                    cols = list(expected_cols)
                    X_eval = X_test[cols].copy()
                else:
                    cols = list(X_test.columns)
                if preprocessor is not None:
                    transformed = preprocessor.transform(X_eval)
                    if hasattr(transformed, "toarray"):
                        transformed = transformed.toarray()
                    X_eval = pd.DataFrame(transformed, columns=cols, index=X_eval.index)
                tree_model = estimator
                model_source = "models/best_model.joblib"

    if tree_model is None:
        tree_model = GradientBoostingClassifier(random_state=42)
        tree_model.fit(X_train, y_train)
        TREE_FALLBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(tree_model, TREE_FALLBACK_PATH)
        model_source = "GradientBoostingClassifier (models/shap_tree_model.joblib)"

    return tree_model, X_eval, dataset_source, model_source


def _normalize_shap_values(
    shap_values: Any,
) -> Tuple[Any, Optional[np.ndarray], np.ndarray]:
    """Convert SHAP outputs (list, 2D, or 3D) into plot input, signed 2D, and mean |SHAP|."""
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            signed_2d = np.asarray(shap_values[1], dtype="float64")
            return signed_2d, signed_2d, np.mean(np.abs(signed_2d), axis=0)
        stacked = np.stack([np.abs(np.asarray(v, dtype="float64")) for v in shap_values], axis=0)
        return shap_values, None, np.mean(stacked, axis=(0, 1))

    arr = np.asarray(shap_values, dtype="float64")
    if arr.ndim == 3:
        if arr.shape[2] == 2:
            signed_2d = arr[:, :, 1]
            return signed_2d, signed_2d, np.mean(np.abs(signed_2d), axis=0)
        plot_list = [arr[:, :, c] for c in range(arr.shape[2])]
        return plot_list, None, np.mean(np.abs(arr), axis=(0, 2))

    return arr, arr, np.mean(np.abs(arr), axis=0)


def build_insights(
    feature_importance: np.ndarray,
    signed_2d: Optional[np.ndarray],
    X_subset: pd.DataFrame,
    top_n: int = 10,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Aggregate ranked feature rows and concise key insights."""
    features = list(X_subset.columns)
    total = float(np.sum(feature_importance))
    order = np.argsort(feature_importance)[::-1]
    limit = min(top_n, len(order))

    rows: List[Dict[str, Any]] = []
    idx = 0
    while idx < limit:
        f_idx = int(order[idx])
        name = features[f_idx]
        imp = float(feature_importance[f_idx])
        share = (imp / total * 100.0) if total > 0.0 else 0.0

        direction = "Varies by class"
        if signed_2d is not None:
            x_col = X_subset.iloc[:, f_idx].to_numpy(dtype="float64")
            s_col = signed_2d[:, f_idx]
            if float(np.std(x_col)) > 0.0 and float(np.std(s_col)) > 0.0:
                corr = float(np.corrcoef(x_col, s_col)[0, 1])
                if corr > 0.15:
                    direction = "Higher values push prediction up"
                elif corr < -0.15:
                    direction = "Higher values push prediction down"
                else:
                    direction = "Mixed / non-linear effect"
            else:
                direction = "Low variance in subset"

        rows.append(
            {
                "rank": idx + 1,
                "feature": name,
                "mean_abs_shap": imp,
                "share_pct": share,
                "direction": direction,
            }
        )
        idx += 1

    bullets: List[str] = []
    if rows:
        top = rows[0]
        bullets.append(
            f"'{top['feature']}' is the strongest driver with mean |SHAP| "
            f"of {top['mean_abs_shap']:.4f} ({top['share_pct']:.1f}% of total)."
        )
    top_three = rows[:3]
    if top_three:
        share_sum = sum(r["share_pct"] for r in top_three)
        names = ", ".join(r["feature"] for r in top_three)
        bullets.append(
            f"The top {len(top_three)} features ({names}) drive {share_sum:.1f}% "
            "of total attribution across the test subset."
        )
    if len(rows) >= 2:
        low = rows[-1]
        bullets.append(
            f"'{low['feature']}' has the lowest impact ({low['share_pct']:.1f}% share) "
            "among the displayed features."
        )
    return rows, bullets


def generate_shap_report(sample_size: int = 40) -> Tuple[Path, Path, Path]:
    """Compute TreeExplainer SHAP values, save PNG + JSON, and render HTML report."""
    model, X_test, dataset_source, model_source = load_tree_model_and_data()
    count = min(sample_size, len(X_test))
    X_subset = X_test.sample(n=count, random_state=42).reset_index(drop=True)

    # Compute SHAP values with TreeExplainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_subset)
    plot_values, signed_2d, feature_importance = _normalize_shap_values(shap_values)

    # Save summary bar plot (.png)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(plot_values, X_subset, plot_type="bar", show=False)
    plt.title("Global Feature Importance (Mean |SHAP| Value)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close("all")

    # Build insights and save results/shap_report.json
    feature_rows, summary_bullets = build_insights(feature_importance, signed_2d, X_subset)
    report_data = {
        "model_source": model_source,
        "dataset_source": dataset_source,
        "sample_count": int(len(X_subset)),
        "features": list(X_subset.columns),
        "importance": [round(float(val), 6) for val in feature_importance],
        "ranked_features": feature_rows,
        "summary_bullets": summary_bullets,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    # Render HTML report with Jinja2 template
    plot_base64 = base64.b64encode(PLOT_PATH.read_bytes()).decode("ascii")
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    html = env.get_template(TEMPLATE_NAME).render(
        plot_base64=plot_base64,
        feature_rows=feature_rows,
        summary_bullets=summary_bullets,
        dataset_source=dataset_source,
        model_source=model_source,
        sample_count=len(X_subset),
        feature_count=X_subset.shape[1],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(html, encoding="utf-8")

    print(f"Saved plot: {PLOT_PATH}")
    print(f"Saved JSON: {JSON_PATH}")
    print(f"Saved HTML report: {REPORT_PATH}")
    return PLOT_PATH, JSON_PATH, REPORT_PATH


if __name__ == "__main__":
    generate_shap_report()
