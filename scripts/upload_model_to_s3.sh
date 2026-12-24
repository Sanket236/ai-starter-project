#!/usr/bin/env bash
set -euo pipefail

# Configurable paths and S3 destination (override via environment variables)
MODEL_ARTIFACT_PATH="${MODEL_ARTIFACT_PATH:-models/best_model.joblib}"
ARCHIVE_PATH="${ARCHIVE_PATH:-models/model.tar.gz}"
S3_BUCKET="${S3_BUCKET:-my-ml-models-bucket}"
S3_PREFIX="${S3_PREFIX:-sagemaker/ai-starter}"
S3_PREFIX="${S3_PREFIX%/}"
AWS_REGION="${AWS_REGION:-us-east-1}"
DRY_RUN="${DRY_RUN:-false}"

if [ ! -f "${MODEL_ARTIFACT_PATH}" ]; then
  echo "Error: Model artifact not found at '${MODEL_ARTIFACT_PATH}'." >&2
  exit 1
fi

MODEL_DIR="$(dirname "${MODEL_ARTIFACT_PATH}")"
MODEL_FILE="$(basename "${MODEL_ARTIFACT_PATH}")"
tar -czf "${ARCHIVE_PATH}" -C "${MODEL_DIR}" "${MODEL_FILE}"

S3_URI="s3://${S3_BUCKET}/${S3_PREFIX}/model.tar.gz"
echo "Packaged '${ARCHIVE_PATH}' for upload to '${S3_URI}'."

if [ "${DRY_RUN}" = "true" ]; then
  echo "DRY_RUN=true: Skipping actual AWS S3 upload."
  exit 0
fi

aws s3 cp "${ARCHIVE_PATH}" "${S3_URI}" --region "${AWS_REGION}"
echo "Successfully uploaded model artifact to ${S3_URI}."
