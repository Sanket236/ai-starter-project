# AI Starter Project

A starter repository template for AI and machine learning projects with a structured layout, dependency list, and setup script.

## Folder Structure
- src/ — Source code and starter Python scripts
- data/ — Datasets (raw and processed)
- models/ — Saved preprocessing pipelines and model artifacts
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

## Contributing
Contributions are welcome. Fork the repository, create a feature branch, make your changes, and open a pull request.

## Roadmap
- Add model training and evaluation scripts in src/
- Add exploratory analysis notebooks in notebooks/
- Expand project notes and architecture details in docs/

## License
This project is provided under the MIT License for educational and starter template use.
