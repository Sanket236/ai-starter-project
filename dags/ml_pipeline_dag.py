"""Airflow DAG to train, upload a model artifact to S3, and update a SageMaker endpoint."""

from datetime import datetime, timedelta
import os
from pathlib import Path
import shlex
from typing import Any, Dict

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
import boto3
from botocore.exceptions import BotoCoreError, ClientError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_not_found_error(exc: ClientError) -> bool:
    """Return True when a SageMaker describe_* call indicates a missing resource."""
    error = exc.response.get("Error", {})
    code = str(error.get("Code", ""))
    message = str(error.get("Message", "")).lower()
    return code in ("ResourceNotFound", "NotFound") or "could not find" in message


def deploy_sagemaker_model(**context: Any) -> Dict[str, Any]:
    """Create a versioned SageMaker model and create or update the target endpoint."""
    region = os.getenv("AWS_REGION", "us-east-1").strip()
    bucket = os.getenv("S3_BUCKET", "my-ml-models-bucket").strip()
    prefix = os.getenv("S3_PREFIX", "sagemaker/ai-starter").strip().strip("/")
    model_prefix = os.getenv("SAGEMAKER_MODEL_NAME", "ai-starter-model").strip()
    endpoint_name = os.getenv("SAGEMAKER_ENDPOINT_NAME", "ai-starter-endpoint").strip()
    instance_type = os.getenv("SAGEMAKER_INSTANCE_TYPE", "ml.t2.medium").strip()
    role_arn = os.getenv("SAGEMAKER_ROLE_ARN", "").strip()
    image_uri = os.getenv("SAGEMAKER_IMAGE_URI", "").strip()
    dry_run = os.getenv("DRY_RUN", "false").lower() == "true"

    version_tag = str(context.get("ts_nodash") or datetime.utcnow().strftime("%Y%m%dT%H%M%S"))
    version_tag = version_tag.replace("_", "-").replace(":", "").lower()
    model_name = f"{model_prefix}-{version_tag}"
    endpoint_config_name = f"{endpoint_name}-cfg-{version_tag}"
    model_data_url = f"s3://{bucket}/{prefix}/model.tar.gz"

    if dry_run:
        summary = {
            "status": "dry_run",
            "region": region,
            "model_name": model_name,
            "endpoint_config_name": endpoint_config_name,
            "endpoint_name": endpoint_name,
            "model_data_url": model_data_url,
            "instance_type": instance_type,
        }
        print(f"DRY_RUN=true: Skipping boto3 SageMaker API calls. Config: {summary}")
        return summary

    if not role_arn or not image_uri:
        raise ValueError(
            "SAGEMAKER_ROLE_ARN and SAGEMAKER_IMAGE_URI must be set when DRY_RUN is not true."
        )

    sm_client = boto3.client("sagemaker", region_name=region)

    try:
        # Create model if this version does not already exist
        try:
            sm_client.describe_model(ModelName=model_name)
            print(f"SageMaker model already exists: {model_name}")
        except ClientError as exc:
            if not _is_not_found_error(exc):
                raise
            sm_client.create_model(
                ModelName=model_name,
                PrimaryContainer={
                    "Image": image_uri,
                    "ModelDataUrl": model_data_url,
                },
                ExecutionRoleArn=role_arn,
            )
            print(f"Created SageMaker model: {model_name}")

        # Create endpoint configuration referencing the model
        try:
            sm_client.describe_endpoint_config(EndpointConfigName=endpoint_config_name)
            print(f"Endpoint config already exists: {endpoint_config_name}")
        except ClientError as exc:
            if not _is_not_found_error(exc):
                raise
            sm_client.create_endpoint_config(
                EndpointConfigName=endpoint_config_name,
                ProductionVariants=[
                    {
                        "VariantName": "AllTraffic",
                        "ModelName": model_name,
                        "InitialInstanceCount": 1,
                        "InstanceType": instance_type,
                    }
                ],
            )
            print(f"Created endpoint config: {endpoint_config_name}")

        # Create the endpoint on first deploy, or update it in place
        try:
            sm_client.describe_endpoint(EndpointName=endpoint_name)
            response = sm_client.update_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name,
            )
            action = "updated"
        except ClientError as exc:
            if not _is_not_found_error(exc):
                raise
            response = sm_client.create_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name,
            )
            action = "created"

        return {
            "status": action,
            "model_name": model_name,
            "endpoint_config_name": endpoint_config_name,
            "endpoint_name": endpoint_name,
            "endpoint_arn": response.get("EndpointArn", ""),
            "model_data_url": model_data_url,
        }
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(f"SageMaker deployment failed: {exc}") from exc


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="ml_model_deployment_dag",
    default_args=default_args,
    description="Train model, push artifact to S3, and deploy/update SageMaker endpoint.",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    tags=["mlops", "s3", "sagemaker", "deployment"],
) as dag:
    train_model_task = BashOperator(
        task_id="train_model",
        bash_command=f"cd {shlex.quote(str(PROJECT_ROOT))} && python src/tune.py",
    )

    # Step 1: BashOperator that runs the script to push the model artifact to S3
    # Trailing space prevents Airflow from treating bash_command as a Jinja template file
    upload_model_to_s3_task = BashOperator(
        task_id="upload_model_to_s3",
        bash_command=f"cd {shlex.quote(str(PROJECT_ROOT))} && bash scripts/upload_model_to_s3.sh ",
    )

    # Step 2: PythonOperator that calls boto3 to create or update the SageMaker model/endpoint
    deploy_sagemaker_task = PythonOperator(
        task_id="deploy_sagemaker_endpoint",
        python_callable=deploy_sagemaker_model,
    )

    # Step 3: Set task dependencies so deployment runs after training succeeds
    train_model_task >> upload_model_to_s3_task >> deploy_sagemaker_task
