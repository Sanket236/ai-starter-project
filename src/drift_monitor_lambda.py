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
    """Download a CSV, JSON, or JSONL prediction log from S3 into a DataFrame."""
    if not bucket.strip() or not key.strip():
        raise ValueError("S3 bucket and key must be non-empty strings.")
    try:
        resp = s3_client.get_object(Bucket=bucket.strip(), Key=key.strip())
        content = resp["Body"].read().decode("utf-8")
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(f"Failed to read s3://{bucket}/{key}: {exc}") from exc

    if not content.strip():
        raise ValueError(f"S3 object s3://{bucket}/{key} is empty.")

    lower = key.lower()
    if lower.endswith((".jsonl", ".ndjson")):
        df = pd.read_json(io.StringIO(content), lines=True)
    elif lower.endswith(".json"):
        df = pd.read_json(io.StringIO(content))
    else:
        df = pd.read_csv(io.StringIO(content))

    if df.empty:
        raise ValueError(f"Parsed DataFrame from s3://{bucket}/{key} is empty.")
    return df


def detect_feature_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    threshold: float = DEFAULT_DRIFT_THRESHOLD,
    feature_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute two-sample KS distance for common numeric feature columns."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")

    base_num = list(baseline_df.select_dtypes(include="number").columns)
    curr_num = set(current_df.select_dtypes(include="number").columns)
    common = [c for c in base_num if c in curr_num]
    if feature_columns:
        requested = set(feature_columns)
        cols = [c for c in common if c in requested]
    else:
        cols = common

    if not cols:
        raise ValueError("No common numeric columns found for drift comparison.")

    feature_results: Dict[str, Dict[str, Any]] = {}
    drifted_features: List[str] = []
    max_distance = 0.0

    idx = 0
    while idx < len(cols):
        col = cols[idx]
        base_vals = pd.to_numeric(baseline_df[col], errors="coerce").dropna().to_numpy(dtype="float64")
        curr_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy(dtype="float64")
        idx += 1
        if base_vals.size < 2 or curr_vals.size < 2:
            continue

        stat = ks_2samp(base_vals, curr_vals)
        distance = round(float(stat.statistic), 4)
        p_value = round(float(stat.pvalue), 4)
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

    if not feature_results:
        raise ValueError("No features had at least 2 numeric samples for KS testing.")

    return {
        "threshold": threshold,
        "max_ks_distance": max_distance,
        "drift_detected": bool(drifted_features),
        "drifted_features": drifted_features,
        "feature_results": feature_results,
    }


def publish_sns_alert(sns_client, topic_arn: str, subject: str, payload: Dict[str, Any]) -> str:
    """Publish a structured drift alert JSON message to Amazon SNS."""
    if not topic_arn.strip():
        raise ValueError("SNS_TOPIC_ARN must be set to publish drift alerts.")
    resp = sns_client.publish(
        TopicArn=topic_arn.strip(),
        Subject=subject[:100],
        Message=json.dumps(payload, indent=2),
    )
    return str(resp.get("MessageId", ""))


def lambda_handler(event: Optional[Dict[str, Any]], context: Any) -> Dict[str, Any]:
    """AWS Lambda entrypoint triggered daily by CloudWatch Events / EventBridge."""
    data = event if isinstance(event, dict) else {}
    try:
        region = str(data.get("region") or os.getenv("AWS_REGION", DEFAULT_REGION))
        bucket = str(data.get("bucket") or os.getenv("LOG_BUCKET", "")).strip()
        base_key = str(data.get("baseline_key") or os.getenv("BASELINE_S3_KEY", "")).strip()
        curr_key = str(data.get("current_key") or os.getenv("CURRENT_S3_KEY", "")).strip()
        topic_arn = str(data.get("sns_topic_arn") or os.getenv("SNS_TOPIC_ARN", "")).strip()

        raw_thresh = data.get("drift_threshold")
        if raw_thresh is None:
            raw_thresh = os.getenv("DRIFT_THRESHOLD", str(DEFAULT_DRIFT_THRESHOLD))
        threshold = float(raw_thresh)

        raw_cols = data.get("feature_columns")
        if raw_cols is None:
            env_cols = os.getenv("FEATURE_COLUMNS", "").strip()
            cols = [c.strip() for c in env_cols.split(",") if c.strip()] if env_cols else None
        elif isinstance(raw_cols, list):
            cols = [str(c).strip() for c in raw_cols if str(c).strip()]
        else:
            raise ValueError("feature_columns must be a list of column names.")

        if not bucket or not base_key or not curr_key:
            raise ValueError("LOG_BUCKET, BASELINE_S3_KEY, and CURRENT_S3_KEY are required.")

        s3 = boto3.client("s3", region_name=region)
        report = detect_feature_drift(
            load_s3_dataframe(s3, bucket, base_key),
            load_s3_dataframe(s3, bucket, curr_key),
            threshold=threshold,
            feature_columns=cols,
        )

        alert_sent = False
        msg_id = ""
        if report["drift_detected"]:
            sns = boto3.client("sns", region_name=region)
            alert = {
                "alert": "MODEL_DATA_DRIFT_DETECTED",
                "bucket": bucket,
                "baseline_key": base_key,
                "current_key": curr_key,
                **report,
            }
            msg_id = publish_sns_alert(
                sns,
                topic_arn,
                f"Model Drift Alert (max KS={report['max_ks_distance']:.4f})",
                alert,
            )
            alert_sent = True

        body = {
            "drift_detected": report["drift_detected"],
            "alert_sent": alert_sent,
            "sns_message_id": msg_id,
            "summary": report,
        }
        return {"statusCode": 200, "body": json.dumps(body)}
    except ValueError as exc:
        return {"statusCode": 400, "body": json.dumps({"error": str(exc)})}
    except Exception as exc:
        return {"statusCode": 500, "body": json.dumps({"error": str(exc)})}
