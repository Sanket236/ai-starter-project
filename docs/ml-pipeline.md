# ML & MLOps Pipeline Reference

All modules in `Sanket236/ai-starter-project` follow a structured repository layout designed to separate code, automation, templates, datasets, artifacts, and logs.

## Folder Layout
- `src/` — Core Python scripts for data ingestion, preprocessing, modeling, serving, explainability, and distributed logging
- `dags/` — Apache Airflow DAG definitions for automated deployment pipelines
- `scripts/` — Shell helper scripts for packaging model artifacts and cloud uploads
- `data/` — Raw, processed, and selected feature datasets
- `models/` — Saved preprocessing pipelines, model weights, TensorFlow SavedModels, ONNX exports, Q-tables, and TFLite models
- `results/` — Benchmarking CSVs, tuned parameters, evaluation metrics, plots, JSON outputs, and HTML reports
- `templates/` — Jinja2 HTML templates for evaluation and explainability reports
- `logs/` — Data ingestion logs and TensorBoard training logs (including distributed per-replica runs)
- `notebooks/` — Jupyter notebooks for experimentation
- `docs/` — MkDocs portfolio and documentation pages

## Pipeline Stage Summary

| Stage | Script / Config | Key Output / Result |
| :--- | :--- | :--- |
| Data Ingestion | `src/ingest_data.py` | `data/raw/winequality-red.csv`, `logs/ingestion.log` |
| Data Preprocessing | `src/preprocess.py` | `models/preprocessing_pipeline.joblib` |
| Feature Selection | `src/feature_selection.py` | `data/selected_features.csv` |
| Model Benchmarking | `src/benchmark.py` | `results/benchmark.csv` |
| Hyperparameter Tuning | `src/tune.py` | `models/best_model.joblib`, `results/best_params.json` |
| Dense Neural Network | `src/model_builder.py` | Compiled Keras `Sequential` model |
| CNN & TensorBoard | `src/train_cnn.py` | `models/cnn_cifar10.h5`, `logs/fit/` |
| LSTM Forecasting | `src/forecast.py` | `forecasts.csv`, `results/forecast_plot.png` |
| Evaluation Dashboard | `src/evaluate_dashboard.py`, `templates/dashboard.html` | `results/metrics.json`, `results/roc_curve.png`, `results/pr_curve.png`, `results/evaluation_dashboard.html` |
| Transfer Learning & SavedModel | `src/transfer_learning_export.py` | `models/saved_model/` |
| AWS SageMaker Client | `src/sagemaker_client.py` | Top-3 predicted classes and probabilities (console output) |
| AWS Lambda Drift Monitor | `src/drift_monitor_lambda.py`, `template.yaml` | Two-sample KS drift check and SNS JSON alert |
| Sentiment Analysis Flask API | `src/train_sentiment.py`, `src/sentiment_api.py` | `models/tfidf_vectorizer.joblib`, `models/sentiment_model.joblib`, `results/sentiment_metrics.json`, `POST /predict`, `GET /health` |
| Transformer ONNX Export | `src/export_onnx.py` | `models/bert_news.onnx` |
| RL / Q-Learning Visualization | `src/q_learning.py`, `src/visualize_policy.py` | `models/q_table.npy`, `policy.png` |
| Edge AI / TFLite Inference | `src/convert_to_tflite.py`, `src/tflite_inference.py` | `models/model.tflite`, top-3 predicted classes |
| SHAP Explainability Report | `src/shap_report.py`, `templates/shap_report.html` | `results/shap_summary_bar.png`, `results/shap_report.json`, `results/shap_report.html` |
| Airflow Deployment Pipeline | `dags/ml_pipeline_dag.py`, `scripts/upload_model_to_s3.sh` | `models/model.tar.gz`, S3 upload, and SageMaker endpoint update |
| Distributed TensorBoard | `src/distributed_tensorboard.py` | `logs/distributed/<run_id>/replica_<id>/` |

## Local Setup & Run Commands

1. Clone the repository and create a virtual environment:

```bash
git clone [https://github.com/Sanket236/ai-starter-project.git](https://github.com/Sanket236/ai-starter-project.git)
cd ai-starter-project
python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux / Git Bash: source venv/bin/activate
pip install -r requirements.txt
```

2. Run individual stages as needed:

```bash
python src/ingest_data.py
python src/preprocess.py
python src/benchmark.py
python src/tune.py
python src/train_sentiment.py
python src/sentiment_api.py
python src/q_learning.py
python src/shap_report.py
python src/distributed_tensorboard.py --epochs 3
```

3. Preview the documentation site locally:

```bash
mkdocs serve
```
