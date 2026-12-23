"""Generate a SHAP bar summary plot and embed it with key insights into an HTML report."""

import base64
from datetime import datetime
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "winequality-red.csv"
TEMPLATE_DIR = PROJECT_ROOT / "templates"
TEMPLATE_NAME = "shap_report.html"
PLOT_PATH = PROJECT_ROOT / "results" / "shap_summary_bar.png"
REPORT_PATH = PROJECT_ROOT / "results" / "shap_report.html"


def _load_dataset() -> Tuple[pd.DataFrame, pd.Series, str]:
    """Load the cached Wine Quality dataset, or fall back to sklearn's built-in wine dataset."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, sep=";")
        if df.shape[1] == 1:
            df = pd.read_csv(DATA_PATH)
        if "quality" in df.columns:
            X = df.drop(columns=["quality"]).select_dtypes(include="number").dropna()
            y = (df.loc[X.index, "quality"] >= 6).astype(int)
            return X, y, "data/raw/winequality-red.csv"

    wine_bundle = load_wine(as_frame=True)
    X_fallback = wine_bundle.data.copy()
    y_fallback = wine_bundle.target.copy()
    return X_fallback, y_fallback, "sklearn.datasets.load_wine (fallback)"


def load_model_and_data() -> Tuple[Any, pd.DataFrame, pd.DataFrame, str, str]:
    """Load the trained model (or fit a fallback) and return train/test splits."""
    X, y, dataset_source = _load_dataset()
    X_train, X_test, y_train, _y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = None
    model_source = ""
    if MODEL_PATH.exists():
        candidate = joblib.load(MODEL_PATH)
        expected_cols = getattr(candidate, "feature_names_in_", None)
        if expected_cols is None:
            model = candidate
            model_source = "models/best_model.joblib"
        elif all(col in X.columns for col in expected_cols):
            cols = list(expected_cols)
            X_train = X_train[cols]
            X_test = X_test[cols]
            model = candidate
            model_source = "models/best_model.joblib"

    if model is None:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        model.fit(X_train, y_train)
        model_source = "LogisticRegression pipeline (fallback)"

    return model, X_train, X_test, dataset_source, model_source


def compute_shap_values(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    background_size: int = 50,
    test_size: int = 40,
) -> Tuple[Any, pd.DataFrame]:
    """Create a shap.Explainer for the trained model and compute values for a test subset."""
    bg_count = min(background_size, len(X_train))
    sub_count = min(test_size, len(X_test))

    X_background = X_train.sample(n=bg_count, random_state=42)
    X_subset = X_test.sample(n=sub_count, random_state=42).reset_index(drop=True)
    feature_names = list(X_background.columns)

    def predict_fn(data: Any) -> np.ndarray:
        frame = pd.DataFrame(data, columns=feature_names)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(frame)
        return model.predict(frame)

    # Step 1: Create a shap.Explainer for the trained model
    explainer = shap.Explainer(predict_fn, X_background)

    # Step 2: Calculate SHAP values for the test subset
    explanation = explainer(X_subset)
    return explanation, X_subset


def save_summary_bar_plot(
    explanation: Any,
    X_subset: pd.DataFrame,
    output_path: Path = PLOT_PATH,
) -> Tuple[Path, np.ndarray]:
    """Render shap.summary_plot with plot_type='bar' and save it as a .png file."""
    raw_values = np.asarray(explanation.values)

    if raw_values.ndim == 3:
        if raw_values.shape[2] == 2:
            plot_values: Any = raw_values[:, :, 1]
        else:
            plot_values = [raw_values[:, :, c] for c in range(raw_values.shape[2])]
    else:
        plot_values = raw_values

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))

    # Step 3: Use shap.summary_plot with plot_type='bar' and save as .png
    shap.summary_plot(plot_values, X_subset, plot_type="bar", show=False)
    plt.title("Global Feature Importance (Mean |SHAP| Value)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    return output_path, raw_values


def extract_key_insights(
    raw_values: np.ndarray,
    X_subset: pd.DataFrame,
    top_n: int = 10,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Rank features by mean |SHAP| impact and generate concise insight bullets."""
    signed_2d: Optional[np.ndarray]
    if raw_values.ndim == 3:
        if raw_values.shape[2] == 2:
            signed_2d = raw_values[:, :, 1]
            mean_abs = np.mean(np.abs(signed_2d), axis=0)
        else:
            signed_2d = None
            mean_abs = np.mean(np.abs(raw_values), axis=(0, 2))
    else:
        signed_2d = raw_values
        mean_abs = np.mean(np.abs(signed_2d), axis=0)

    feature_names = list(X_subset.columns)
    total_importance = float(np.sum(mean_abs))
    sorted_indices = np.argsort(mean_abs)[::-1]
    limit = min(top_n, len(sorted_indices))

    feature_rows: List[Dict[str, Any]] = []
    idx = 0
    while idx < limit:
        feat_idx = int(sorted_indices[idx])
        feat_name = feature_names[feat_idx]
        importance = float(mean_abs[feat_idx])
        share = (importance / total_importance * 100.0) if total_importance > 0.0 else 0.0

        direction = "Varies by class"
        if signed_2d is not None:
            feat_vals = X_subset.iloc[:, feat_idx].to_numpy(dtype="float64")
            shap_col = signed_2d[:, feat_idx].astype("float64")
            if float(np.std(feat_vals)) > 0.0 and float(np.std(shap_col)) > 0.0:
                corr = float(np.corrcoef(feat_vals, shap_col)[0, 1])
                if corr > 0.15:
                    direction = "Higher values push prediction up"
                elif corr < -0.15:
                    direction = "Higher values push prediction down"
                else:
                    direction = "Mixed / non-linear effect"
            else:
                direction = "Low variance in subset"

        feature_rows.append(
            {
                "rank": idx + 1,
                "feature": feat_name,
                "mean_abs_shap": importance,
                "share_pct": share,
                "direction": direction,
            }
        )
        idx += 1

    bullets: List[str] = []
    if feature_rows:
        top_feat = feature_rows[0]
        bullets.append(
            f"'{top_feat['feature']}' is the strongest overall driver with a mean |SHAP| "
            f"impact of {top_feat['mean_abs_shap']:.4f} ({top_feat['share_pct']:.1f}% of total)."
        )

    top_three = feature_rows[:3]
    if top_three:
        top_three_share = sum(row["share_pct"] for row in top_three)
        top_three_names = ", ".join(row["feature"] for row in top_three)
        bullets.append(
            f"The top {len(top_three)} features ({top_three_names}) account for "
            f"{top_three_share:.1f}% of the total feature attribution across the test subset."
        )

    if len(feature_rows) >= 2:
        least_feat = feature_rows[-1]
        bullets.append(
            f"'{least_feat['feature']}' contributes comparatively little "
            f"({least_feat['share_pct']:.1f}% share) in the analyzed table, making it a "
            "candidate for review during feature selection."
        )

    return feature_rows, bullets


def render_html_report(
    plot_path: Path,
    feature_rows: List[Dict[str, Any]],
    summary_bullets: List[str],
    dataset_source: str,
    model_source: str,
    sample_count: int,
    feature_count: int,
    report_path: Path = REPORT_PATH,
) -> Path:
    """Embed the base64 PNG summary plot and insights into the Jinja2 HTML template."""
    if not plot_path.exists():
        raise FileNotFoundError(f"Summary plot not found: {plot_path}")

    plot_base64 = base64.b64encode(plot_path.read_bytes()).decode("ascii")
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(TEMPLATE_NAME)

    # Step 4: Embed the image and key insights into an HTML template
    html_content = template.render(
        plot_base64=plot_base64,
        feature_rows=feature_rows,
        summary_bullets=summary_bullets,
        dataset_source=dataset_source,
        model_source=model_source,
        sample_count=sample_count,
        feature_count=feature_count,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html_content, encoding="utf-8")
    return report_path


def run_shap_reporting() -> Tuple[Path, Path]:
    """Execute the full SHAP explainability plot and HTML report pipeline."""
    model, X_train, X_test, dataset_source, model_source = load_model_and_data()
    explanation, X_subset = compute_shap_values(model, X_train, X_test)
    plot_path, raw_values = save_summary_bar_plot(explanation, X_subset, output_path=PLOT_PATH)
    feature_rows, summary_bullets = extract_key_insights(raw_values, X_subset)
    report_path = render_html_report(
        plot_path=plot_path,
        feature_rows=feature_rows,
        summary_bullets=summary_bullets,
        dataset_source=dataset_source,
        model_source=model_source,
        sample_count=len(X_subset),
        feature_count=X_subset.shape[1],
        report_path=REPORT_PATH,
    )

    print(f"Saved SHAP summary plot to: {plot_path}")
    print(f"Saved HTML report to: {report_path}")
    return plot_path, report_path


if __name__ == "__main__":
    run_shap_reporting()
