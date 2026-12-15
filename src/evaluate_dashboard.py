"""Generate evaluation metrics JSON, ROC/PR curve plots, and an HTML dashboard."""

import base64
import json
from pathlib import Path
import webbrowser
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jinja2 import Environment, FileSystemLoader, select_autoescape
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS_JSON_PATH = Path("results/metrics.json")
ROC_PNG_PATH = Path("results/roc_curve.png")
PR_PNG_PATH = Path("results/pr_curve.png")
TEMPLATE_DIR = Path("templates")
TEMPLATE_NAME = "dashboard.html"
DASHBOARD_HTML_PATH = Path("results/evaluation_dashboard.html")


def compute_and_save_metrics(y_true, y_pred, y_proba, output_path: Path) -> dict:
    """Compute classification metrics and save them to a JSON file."""
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def save_roc_curve(y_true, y_proba, roc_auc: float, output_path: Path) -> None:
    """Generate and save the ROC curve plot as a PNG image."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_pr_curve(y_true, y_proba, pr_auc: float, output_path: Path) -> None:
    """Generate and save the Precision-Recall curve plot as a PNG image."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    plt.plot(
        recall_vals,
        precision_vals,
        linewidth=2,
        label=f"PR Curve (AP = {pr_auc:.4f})",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (PR) Curve")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def encode_image_base64(image_path: Path) -> str:
    """Read a PNG file and return a base64 data URI for embedding in HTML."""
    if not image_path.exists():
        raise FileNotFoundError(f"Curve image not found: {image_path}")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_dashboard(
    metrics: dict,
    roc_image_path: Path,
    pr_image_path: Path,
    output_html_path: Path,
) -> Path:
    """Render the Jinja2 HTML template with metrics and embedded ROC/PR plots."""
    if not TEMPLATE_DIR.exists():
        raise FileNotFoundError(f"Template directory missing: {TEMPLATE_DIR}")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(TEMPLATE_NAME)

    html_content = template.render(
        title="Model Evaluation Dashboard",
        model_name="LogisticRegression (StandardScaler Pipeline)",
        dataset_name="UCI Wine (Binary Class 0 vs Rest)",
        metrics=metrics,
        roc_curve_src=encode_image_base64(roc_image_path),
        pr_curve_src=encode_image_base64(pr_image_path),
    )

    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    output_html_path.write_text(html_content, encoding="utf-8")
    return output_html_path


def build_evaluation_dashboard(open_in_browser: bool = True) -> Path:
    """Train classifier, save metrics JSON, generate curves, and open HTML dashboard."""
    try:
        dataset = load_wine()
        X = dataset.data
        y = (dataset.target == 0).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_and_save_metrics(y_test, y_pred, y_proba, METRICS_JSON_PATH)
        save_roc_curve(y_test, y_proba, metrics["roc_auc"], ROC_PNG_PATH)
        save_pr_curve(y_test, y_proba, metrics["pr_auc"], PR_PNG_PATH)

        dashboard_path = render_dashboard(
            metrics=metrics,
            roc_image_path=ROC_PNG_PATH,
            pr_image_path=PR_PNG_PATH,
            output_html_path=DASHBOARD_HTML_PATH,
        )
    except Exception as exc:
        raise RuntimeError(f"Evaluation dashboard generation failed: {exc}") from exc

    print(f"Saved metrics JSON to: {METRICS_JSON_PATH}")
    print(f"Saved ROC curve to: {ROC_PNG_PATH}")
    print(f"Saved PR curve to: {PR_PNG_PATH}")
    print(f"Rendered HTML dashboard at: {dashboard_path}")

    if open_in_browser:
        try:
            webbrowser.open(dashboard_path.resolve().as_uri())
        except Exception:
            pass

    return dashboard_path


if __name__ == "__main__":
    build_evaluation_dashboard(open_in_browser=True)
