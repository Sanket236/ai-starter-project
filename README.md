# AI Starter Project

A starter repository template for AI and machine learning projects with a structured layout, dependency list, and setup script.

## Folder Structure
- src/ — Source code and starter Python scripts
- dags/ — Apache Airflow DAG definitions for automated ML pipelines
- scripts/ — Shell helper scripts for artifact packaging and cloud uploads
- data/ — Datasets (raw, processed, and selected feature outputs)
- models/ — Saved preprocessing pipelines, model artifacts, TensorFlow SavedModels, ONNX exports, Q-tables, and TFLite models
- results/ — Model benchmarking outputs, tuning parameters, forecast plots, and evaluation reports
- templates/ — Jinja2 HTML templates for model evaluation reports
- logs/ — Ingestion logs and TensorBoard training logs (including distributed per-replica logs)
- notebooks/ — Jupyter notebooks for experiments
- docs/ — Project documentation and notes

## Setup Instructions

1. Clone the repository:
   git clone https://github.com/Sanket236/ai-starter-project.git
   cd ai-starter-project

2. Run the setup script or set up manually:
- Using setup.sh (Linux / macOS / Git Bash):
     bash setup.sh

- Manual setup:
     python -m venv venv

     Activate the virtual environment:
- Windows (Command Prompt / PowerShell): venv\Scripts\activate
- macOS / Linux / Git Bash: source venv/bin/activate

     Install dependencies:
     pip install -r requirements.txt

3. Run the starter script:
   python src/starter.py

## Data Ingestion
The data ingestion script is at src/ingest_data.py and uses the UCI Wine Quality dataset:
- Checks data/raw/winequality-red.csv first and downloads it only if not already present.
- Caches the dataset inside data/raw/.
- Logs the timestamp, file size in bytes, and download/cache status to logs/ingestion.log.

Run it with:
   python src/ingest_data.py

## Data Preprocessing Pipeline
The reusable preprocessing pipeline is at src/preprocess.py using scikit-learn Transformers:
- MedianImputer: Custom TransformerMixin class that imputes missing numeric values using column medians.
- IQRClipper: Custom TransformerMixin class that clips numeric outliers using Interquartile Range (IQR) bounds.
- Combines both transformers into a scikit-learn Pipeline object.
- Fits the pipeline on the dataset and saves it with joblib to models/preprocessing_pipeline.joblib for later reuse.

Run it with:
   python src/preprocess.py

## Feature Selection
The feature selection script is at src/feature_selection.py using scikit-learn feature selection:
- Uses SelectKBest with mutual_info_classif to score and rank features on training data.
- Retains the top K features and exports the selected feature list to data/selected_features.csv.

Run it with:
   python src/feature_selection.py

## Model Benchmarking
The model benchmarking script is at src/benchmark.py:
- Evaluates LogisticRegression, DecisionTreeClassifier, and KNeighborsClassifier using cross-validation.
- Records accuracy, precision, and recall in a pandas DataFrame.
- Saves the benchmarking results to results/benchmark.csv.

Run it with:
   python src/benchmark.py

## Hyperparameter Tuning
The hyperparameter tuning pipeline is at src/tune.py:
- Runs 5-fold cross-validation with GridSearchCV on a scaled LogisticRegression pipeline.
- Logs the best parameters and score to results/best_params.json.
- Saves the best estimator with joblib to models/best_model.joblib.

Run it with:
   python src/tune.py

## Dense Neural Network Builder
The reusable Keras model builder is at src/model_builder.py:
- build_dense_model() accepts layer_sizes and activation along with configurable optimizer and loss arguments.
- Instantiates a Keras Sequential model and appends Dense layers in a loop.
- Compiles the network and returns the compiled keras.Model object.

Run it with:
   python src/model_builder.py

## CNN Training & TensorBoard Monitoring
The CNN training script is at src/train_cnn.py:
- Configures a Keras TensorBoard callback with log_dir under logs/fit/ to record accuracy per epoch.
- Trains a three-layer CNN on CIFAR-10 with the callback enabled.
- Saves the trained model to models/cnn_cifar10.h5.

Run training with:
   python src/train_cnn.py

Launch TensorBoard to visualize metrics:
   tensorboard --logdir logs/fit

## LSTM Forecasting Pipeline
The forecasting script is at src/forecast.py:
- Loads the trained LSTM model from models/lstm_model.h5.
- Generates predictions across the test horizon.
- Writes dates and predicted values to forecasts.csv.
- Plots actual vs predicted values with matplotlib and saves the chart to results/forecast_plot.png.

Run it with:
   python src/forecast.py

## Model Evaluation Dashboard
The evaluation dashboard script is at src/evaluate_dashboard.py:
- Computes accuracy, precision, recall, F1 score, ROC AUC, and PR AUC and saves them to results/metrics.json.
- Generates ROC and Precision-Recall curve plots at results/roc_curve.png and results/pr_curve.png.
- Renders templates/dashboard.html using Jinja2 with embedded ROC and PR curve images to results/evaluation_dashboard.html.
- Opens the generated HTML dashboard in the default web browser for review.

Run it with:
   python src/evaluate_dashboard.py

## Transfer Learning & SavedModel Serving
The transfer learning and deployment export script is at src/transfer_learning_export.py:
- Loads a pretrained MobileNetV2 network and sets the unfrozen top layers to trainable.
- Fine-tunes the model for a few epochs using Adam with a low learning rate (1e-5).
- Packages the fine-tuned model into a TensorFlow SavedModel at models/saved_model/ using tf.saved_model.save().
- Reloads the SavedModel with tf.saved_model.load() and runs inference on a test image to verify serving readiness.

Run it with:
   python src/transfer_learning_export.py

## Cloud Endpoint Inference Client (AWS SageMaker)
The cloud inference client script is at src/sagemaker_client.py:
- Configures a boto3 sagemaker-runtime client using AWS_REGION and an optional IAM role (SAGEMAKER_ROLE_ARN via STS).
- Reads and preprocesses an input image with Pillow and NumPy into shape (1, 96, 96, 3) normalized to [0, 1].
- Calls invoke_endpoint with the JSON-serialized image payload.
- Parses the prediction response and displays the top-3 predicted classes and probabilities.

Set your environment variables (see .env.example) and run it with:
   python src/sagemaker_client.py

## Model Monitoring & Data Drift Alert (AWS Lambda)
The scheduled drift monitoring Lambda script is at src/drift_monitor_lambda.py (deployment template at template.yaml):
- Loads baseline and recent batch prediction logs (CSV, JSON, or JSONL) from Amazon S3.
- Computes the two-sample Kolmogorov-Smirnov (KS) statistical distance across common numeric feature distributions using scipy.stats.ks_2samp.
- Publishes a structured JSON alert to Amazon SNS if any feature's KS distance exceeds DRIFT_THRESHOLD.
- Configures a daily CloudWatch Events / EventBridge schedule trigger (rate(1 day)) in template.yaml for automated deployment.

Deploy with AWS SAM:
   sam build
   sam deploy --guided

## Sentiment Analysis Flask API
The NLP training and API serving scripts are at src/train_sentiment.py and src/sentiment_api.py:
- Trains a TF-IDF vectorizer and LinearSVC sentiment classifier and saves them to models/tfidf_vectorizer.joblib and models/sentiment_model.joblib.
- Creates a Flask API with POST /predict and GET /health endpoints, loading both artifacts once at startup.
- Preprocesses incoming raw text (lowercasing, URL removal, symbol cleanup) and runs sentiment prediction.
- Converts LinearSVC decision_function margins into a confidence score (sigmoid for binary, softmax for multiclass) and returns JSON with label and confidence.

Train the artifacts (optional — the API also initializes starter artifacts if missing):
   python src/train_sentiment.py

Start the API:
   python src/sentiment_api.py

## Transformer ONNX Export & Optimization
The ONNX export and validation script is at src/export_onnx.py:
- Loads the fine-tuned sequence classification model and tokenizer from models/bert_news_ft (configurable via BERT_MODEL_DIR, with Hugging Face fallback).
- Wraps the classifier to output raw logits and exports it using torch.onnx.export with dummy input_ids and attention_mask tensors and dynamic batch/sequence axes.
- Saves the exported artifact to models/bert_news.onnx.
- Checks ONNX graph validity with onnx.checker.check_model and verifies numerical parity via an onnxruntime CPU inference pass against PyTorch.

Run it with:
   python src/export_onnx.py

## Reinforcement Learning Policy Visualization
The Q-learning training and policy visualization script is at src/visualize_policy.py:
- Trains a tabular Q-learning agent on a 4x4 GridWorld (with start, goal, and obstacle cells) and saves the learned Q-table to models/q_table.npy (reuses it automatically if already present).
- Extracts the argmax action for each state and maps action indices to directional arrow symbols (↑, →, ↓, ←).
- Plots the grid and draws policy arrows using matplotlib's annotate().
- Exports the visualization to policy.png in the repository root.

Run it with:
   python src/visualize_policy.py

## Edge AI & TFLite Inference
The TensorFlow Lite inference and quantization scripts are at src/tflite_inference.py and src/convert_to_tflite.py:
- Converts the fine-tuned SavedModel at models/saved_model/ into a quantized models/model.tflite artifact using tf.lite.Optimize.DEFAULT.
- Instantiates the TFLite Interpreter (supports ai-edge-litert, tflite-runtime, or tensorflow.lite) with the .tflite model file.
- Allocates tensors, preprocesses an input RGB image (handling both float32 and quantized uint8/int8 inputs), and sets the input tensor.
- Invokes the interpreter, dequantizes or applies softmax to output scores, and prints the top-3 predicted classes with probabilities.

Convert and run inference:
   python src/convert_to_tflite.py
   python src/tflite_inference.py --model models/model.tflite --image data/sample_image.jpg

## SHAP Explainability Summary Report
The SHAP model explainability and reporting script is at src/shap_report.py (template at templates/shap_report.html):
- Creates a shap.Explainer for the trained model (loads models/best_model.joblib with data/raw/winequality-red.csv, falling back cleanly if absent).
- Calculates SHAP values across a sampled test subset.
- Plots global feature importance using shap.summary_plot(..., plot_type="bar") and saves it to results/shap_summary_bar.png.
- Embeds the plot (base64-encoded), key insights, and a ranked feature attribution table into templates/shap_report.html, saving the report to results/shap_report.html.

Run it with:
   python src/shap_report.py

## Automated Model Deployment Pipeline (Apache Airflow)
The Airflow deployment DAG and S3 upload script are at dags/ml_pipeline_dag.py and scripts/upload_model_to_s3.sh:
- Runs model training (python src/tune.py) via a BashOperator before any deployment step.
- Uses a BashOperator to execute scripts/upload_model_to_s3.sh, packaging models/best_model.joblib into model.tar.gz and pushing it to Amazon S3.
- Uses a PythonOperator with boto3 to create a versioned SageMaker model and endpoint configuration, then create or update the SageMaker endpoint.
- Sets explicit dependencies (train_model >> upload_model_to_s3 >> deploy_sagemaker_endpoint) and supports DRY_RUN=true for safe local validation.

Test locally with Airflow:
   export AIRFLOW__CORE__DAGS_FOLDER="$(pwd)/dags"
   export DRY_RUN=true
   airflow tasks test ml_model_deployment_dag upload_model_to_s3 2026-12-24
   airflow tasks test ml_model_deployment_dag deploy_sagemaker_endpoint 2026-12-24

## Distributed Training & Per-Replica TensorBoard Logging
The distributed TensorFlow training script is at src/distributed_tensorboard.py:
- Uses tf.distribute.MirroredStrategy across all visible GPUs (or optional --devices list) with single-device fallback.
- Wraps model creation and compilation inside a with strategy.scope(): block.
- Configures a separate keras.callbacks.TensorBoard callback with a unique log_dir per replica under logs/distributed/<run_id>/replica_<id>/.
- Shards synthetic train/validation datasets using AutoShardPolicy.DATA and scales the global batch size by strategy.num_replicas_in_sync.
- Verifies non-empty TensorBoard event files (*tfevents*) inside every replica directory after training.

Run training:
   python src/distributed_tensorboard.py --epochs 3

View merged logs in TensorBoard:
   tensorboard --logdir logs/distributed/<run_id>

## Contributing
Contributions are welcome. Fork the repository, create a feature branch, make your changes, and open a pull request.

## Roadmap
- Add automated testing and CI checks for scripts in src/
- Add exploratory analysis notebooks in notebooks/
- Expand project notes and architecture details in docs/

## License
This project is provided under the MIT License for educational and starter template use.
