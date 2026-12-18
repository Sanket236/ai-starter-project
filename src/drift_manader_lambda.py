"""AWS Lambda function for scheduled batch prediction drift monitoring."""

import io
import json
import os
from typing import Any, Dict, List, Optional
import boto3
from botocore.exceptions import BotoCoreError, ClientError
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_REGION = os.getenv("AWS_REGION", "us-east-1")
DEFAULT_DRIFT_THRESHOLD = 0.2


def load_s3_dataframe(s3_client, bucket: str, key: str) -> pd.DataFrame:
    """Download a CSV, JSON, or JSONL prediction log file from S3 into a DataFrame."""
    if not bucket or not bucket.strip():
        raise ValueError("S3 bucket name must be a non-empty string.")
    if not key or not key.strip():
        raise ValueError("S3 object key must be a non-empty string.")

    clean_bucket = bucket.strip()
    clean_key = key.strip()

    try:
        response = s3_client.get_object(Bucket=clean_bucket, Key=clean_key)
        raw_content = response["Body"].read().decode("utf-8")
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(
            f"Failed to read s3://{clean_bucket}/{clean_key}: {exc}"
        ) from exc

    if not raw_content.strip():
        raise ValueError(f"S3 object s3://{clean_bucket}/{clean_key} is empty.")

    lower_key = clean_key.lower()
    try:
        if lower_key.endswith(".jsonl") or lower_key.endswith(".ndjson"):
            df = pd.read_json(io.StringIO(raw_content), lines=True)
        elif lower_key.endswith(".json"):
            df = pd.read_json(io.StringIO(raw_content))
        else:
            df = pd.read_csv(io.StringIO(raw_content))
    except Exception as exc:
        raise ValueError(
            f"Could not parse prediction log s3://{clean_bucket}/{clean_key}: {exc}"
        ) from exc

    if df.empty:
        raise ValueError(f"Parsed DataFrame from s3://{clean_bucket}/{clean_key} has no rows.")

    return df


def detect_feature_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    threshold: float = DEFAULT_DRIFT_THRESHOLD,
    feature_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute two-sample KS test distance for each numeric feature distribution."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}.")

    baseline_numeric = list(baseline_df.select_dtypes(include="number").columns)
    current_numeric = set(current_df.select_dtypes(include="number").columns)

    common_columns = [col for col in baseline_numeric if col in current_numeric]
    if feature_columns:
        requested = set(feature_columns)
        columns_to_check = [col for col in common_columns if col in requested]
    else:
        columns_to_check = common_columns

    if not columns_to_check:
        raise ValueError("No common numeric feature columns found between baseline and current logs.")

    feature_results: Dict[str, Dict[str, Any]] = {}
    drifted_features: List[str] = []
    max_distance = 0.0
    evaluated_count = 0

    idx = 0
    while idx < len(columns_to_check):
        col = columns_to_check[idx]
        base_vals = (
            pd.to_numeric(baseline_df[col], errors="coerce")
            .dropna()
            .to_numpy(dtype="float64")
        )
        curr_vals = (
            pd.to_numeric(current_df[col], errors="coerce")
            .dropna()
            .to_numpy(dtype="float64")
        )

        # KS test needs at least 2 observations in each sample
        if base_vals.size < 2 or curr_vals.size < 2:
            idx += 1
            continue

        stat_result = ks_2samp(base_vals, curr_vals)
        distance = round(float(stat_result.statistic), 4)
        p_value = round(float(stat_result.pvalue), 4)
        is_drifted = distance > threshold

        feature_results[col] = {
            "ks_distance": distance,
            "p_value": p_value,
            "baseline_samples": int(base_vals.size),
            "current_samples": int(curr_vals.size),
            "drift_detected": is_drifted,
        }

        if distance > max_distance:
            max_distance = distance
        if is_drifted:
            drifted_features.append(col)

        evaluated_count += 1
        idx += 1

    if evaluated_count == 0:
        raise ValueError("No features had enough valid numeric samples for KS testing.")

    return {
        "threshold": threshold,
        "max_ks_distance": max_distance,
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "feature_results": feature_results,
    }


def publish_sns_alert(
    sns_client,
    topic_arn: str,
    subject: str,
    payload: Dict[str, Any],
) -> str:
    """Publish a structured drift alert JSON message to an AWS SNS topic."""
    if not topic_arn or not topic_arn.strip():
        raise ValueError("SNS_TOPIC_ARN must be set to publish drift alerts.")

    try:
        response = sns_client.publish(
            TopicArn=topic_arn.strip(),
            Subject=subject[:100],
            Message=json.dumps(payload, indent=2),
        )
        return str(response.get("MessageId", ""))
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(f"Failed to publish SNS alert: {exc}") from exc


def lambda_handler(event: Optional[Dict[str, Any]], context: Any) -> Dict[str, Any]:
    """AWS Lambda entrypoint triggered daily by CloudWatch Events / EventBridge."""
    event_data = event if isinstance(event, dict) else {}

    try:
        region = str(event_data.get("region") or os.getenv("AWS_REGION", DEFAULT_REGION))
        bucket = str(event_data.get("bucket") or os.getenv("LOG_BUCKET", "")).strip()
        baseline_key = str(
            event_data.get("baseline_key") or os.getenv("BASELINE_S3_KEY", "")
        ).strip()
        current_key = str(
            event_data.get("current_key") or os.getenv("CURRENT_S3_KEY", "")
        ).strip()
        sns_topic_arn = str(
            event_data.get("sns_topic_arn") or os.getenv("SNS_TOPIC_ARN", "")
        ).strip()

        raw_threshold = event_data.get("drift_threshold")
        if raw_threshold is None:
            raw_threshold = os.getenv("DRIFT_THRESHOLD", str(DEFAULT_DRIFT_THRESHOLD))
        threshold = float(raw_threshold)

        raw_features = event_data.get("feature_columns")
        if raw_features is None:
            env_features = os.getenv("FEATURE_COLUMNS", "").strip()
            if env_features:
                feature_columns = [
                    col.strip() for col in env_features.split(",") if col.strip()
                ]
            else:
                feature_columns = None
        elif isinstance(raw_features, list):
            feature_columns = [str(col).strip() for col in raw_features if str(col).strip()]
        else:
            raise ValueError("feature_columns must be a list of column names.")

        if not bucket or not baseline_key or not current_key:
            raise ValueError(
                "Missing required S3 config: LOG_BUCKET, BASELINE_S3_KEY, and CURRENT_S3_KEY."
            )

        # Step 1: Load baseline and recent prediction logs from S3
        s3_client = boto3.client("s3", region_name=region)
        baseline_df = load_s3_dataframe(s3_client, bucket, baseline_key)
        current_df = load_s3_dataframe(s3_client, bucket, current_key)

        # Step 2: Compute KS statistical distance between distributions
        drift_report = detect_feature_drift(
            baseline_df=baseline_df,
            current_df=current_df,
            threshold=threshold,
            feature_columns=feature_columns,
        )

        # Step 3: Publish an SNS alert if KS distance exceeds threshold
        alert_sent = False
        sns_message_id = ""
        if drift_report["drift_detected"]:
            sns_client = boto3.client("sns", region_name=region)
            alert_payload = {
                "alert": "MODEL_DATA_DRIFT_DETECTED",
                "bucket": bucket,
                "baseline_key": baseline_key,
                "current_key": current_key,
                "threshold": drift_report["threshold"],
                "max_ks_distance": drift_report["max_ks_distance"],
                "drifted_features": drift_report["drifted_features"],
                "feature_results": drift_report["feature_results"],
            }
            subject = (
                f"Model Drift Alert (max KS={drift_report['max_ks_distance']:.4f})"
            )
            sns_message_id = publish_sns_alert(
                sns_client=sns_client,
                topic_arn=sns_topic_arn,
                subject=subject,
                payload=alert_payload,
            )
            alert_sent = True

        result = {
            "drift_detected": drift_report["drift_detected"],
            "alert_sent": alert_sent,
            "sns_message_id": sns_message_id,
            "summary": drift_report,
        }
        return {"statusCode": 200, "body": json.dumps(result)}
    except ValueError as exc:
        return {"statusCode": 400, "body": json.dumps({"error": str(exc)})}
    except Exception as exc:
        return {"statusCode": 500, "body": json.dumps({"error": str(exc)})}
