"""AWS SageMaker Python client for image endpoint inference."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import boto3
from botocore.exceptions import BotoCoreError, ClientError
import numpy as np
from PIL import Image

# Read deployment settings from environment variables to avoid hardcoding secrets
DEFAULT_REGION = os.getenv("AWS_REGION", "us-east-1")
DEFAULT_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "ai-starter-cnn-endpoint")
DEFAULT_ROLE_ARN = os.getenv("SAGEMAKER_ROLE_ARN", "")
MODEL_INPUT_SIZE = (96, 96)

DEFAULT_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def create_sagemaker_runtime_client(
    region_name: str = DEFAULT_REGION,
    role_arn: Optional[str] = DEFAULT_ROLE_ARN,
):
    """Configure and return a boto3 sagemaker-runtime client with region and optional IAM role."""
    if not region_name or not region_name.strip():
        raise ValueError("region_name must be a non-empty AWS region string.")

    clean_region = region_name.strip()
    clean_role = role_arn.strip() if role_arn else ""

    if clean_role:
        sts_client = boto3.client("sts", region_name=clean_region)
        assumed = sts_client.assume_role(
            RoleArn=clean_role,
            RoleSessionName="SkillPilotsInferenceSession",
        )
        credentials = assumed["Credentials"]
        return boto3.client(
            "sagemaker-runtime",
            region_name=clean_region,
            aws_access_key_id=credentials["AccessKeyId"],
            aws_secret_access_key=credentials["SecretAccessKey"],
            aws_session_token=credentials["SessionToken"],
        )

    return boto3.client("sagemaker-runtime", region_name=clean_region)


def preprocess_image(
    image_path: Path,
    target_size: Tuple[int, int] = MODEL_INPUT_SIZE,
) -> np.ndarray:
    """Read an image file, convert to RGB, resize, normalize, and add a batch dimension."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if target_size[0] <= 0 or target_size[1] <= 0:
        raise ValueError(f"Invalid target_size: {target_size}. Dimensions must be positive.")

    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB")
        resized_image = rgb_image.resize(target_size)
        image_array = np.asarray(resized_image, dtype="float32") / 255.0

    # Add batch dimension -> shape (1, height, width, 3) to match model input shape
    return np.expand_dims(image_array, axis=0)


def invoke_image_endpoint(
    client,
    endpoint_name: str,
    image_batch: np.ndarray,
) -> Dict:
    """Serialize preprocessed image batch to JSON and call SageMaker invoke_endpoint."""
    if not endpoint_name or not endpoint_name.strip():
        raise ValueError("endpoint_name must be a non-empty string.")
    if image_batch.ndim != 4 or image_batch.shape[-1] != 3:
        raise ValueError(
            f"Expected 4D RGB tensor (batch, H, W, 3), got shape {image_batch.shape}."
        )

    payload = json.dumps({"instances": image_batch.tolist()})

    try:
        response = client.invoke_endpoint(
            EndpointName=endpoint_name.strip(),
            ContentType="application/json",
            Accept="application/json",
            Body=payload.encode("utf-8"),
        )
        raw_body = response["Body"].read().decode("utf-8")
        return json.loads(raw_body)
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(f"AWS endpoint invocation failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Endpoint returned invalid JSON response: {exc}") from exc


def parse_top_k_predictions(
    response_data: Dict,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    top_k: int = 3,
) -> List[Tuple[int, str, float]]:
    """Parse endpoint JSON response and return top-k (class_index, label, probability) tuples."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if isinstance(response_data, dict):
        if "predictions" in response_data:
            raw_scores = response_data["predictions"]
        elif "probabilities" in response_data:
            raw_scores = response_data["probabilities"]
        else:
            raise ValueError(
                "Response JSON must contain a 'predictions' or 'probabilities' key."
            )
    elif isinstance(response_data, list):
        raw_scores = response_data
    else:
        raise ValueError(f"Unexpected response format: {type(response_data).__name__}")

    scores_array = np.asarray(raw_scores, dtype="float32")
    if scores_array.ndim == 2:
        scores_array = scores_array[0]
    if scores_array.ndim != 1 or scores_array.size == 0:
        raise ValueError(f"Expected non-empty 1D probabilities, got shape {scores_array.shape}.")

    # Apply softmax only if raw logits are returned instead of probabilities
    total_prob = float(np.sum(scores_array))
    if np.any(scores_array < 0.0) or not (0.98 <= total_prob <= 1.02):
        shifted = scores_array - float(np.max(scores_array))
        exp_scores = np.exp(shifted)
        scores_array = exp_scores / float(np.sum(exp_scores))

    limit = min(top_k, int(scores_array.size))
    top_indices = np.argsort(scores_array)[::-1][:limit]

    results: List[Tuple[int, str, float]] = []
    idx = 0
    while idx < len(top_indices):
        class_idx = int(top_indices[idx])
        if class_idx < len(class_names):
            label = class_names[class_idx]
        else:
            label = f"class_{class_idx}"
        probability = float(scores_array[class_idx])
        results.append((class_idx, label, probability))
        idx += 1

    return results


def display_top_predictions(predictions: Sequence[Tuple[int, str, float]]) -> None:
    """Print ranked top-k class probabilities in a readable format."""
    print(f"\nTop-{len(predictions)} Predicted Classes:")
    rank = 0
    while rank < len(predictions):
        class_idx, label, prob = predictions[rank]
        print(f"  {rank + 1}. {label} (class {class_idx}): {prob * 100:.2f}% ({prob:.4f})")
        rank += 1


def predict_image(
    image_path: str,
    endpoint_name: str = DEFAULT_ENDPOINT_NAME,
    region_name: str = DEFAULT_REGION,
    role_arn: Optional[str] = DEFAULT_ROLE_ARN,
) -> List[Tuple[int, str, float]]:
    """Run the full client workflow: configure boto3, preprocess, invoke, and display top-3."""
    # Step 1: Configure boto3 client with region and optional role
    runtime_client = create_sagemaker_runtime_client(
        region_name=region_name,
        role_arn=role_arn,
    )

    # Step 2: Read and preprocess the image to match model input shape
    image_batch = preprocess_image(Path(image_path), target_size=MODEL_INPUT_SIZE)

    # Step 3: Call invoke_endpoint with the serialized image payload
    response_data = invoke_image_endpoint(
        client=runtime_client,
        endpoint_name=endpoint_name,
        image_batch=image_batch,
    )

    # Step 4: Parse the response and display top-3 class probabilities
    top_predictions = parse_top_k_predictions(response_data, top_k=3)
    display_top_predictions(top_predictions)
    return top_predictions


if __name__ == "__main__":
    sample_path = os.getenv("TEST_IMAGE_PATH", "data/sample_image.jpg")
    predict_image(image_path=sample_path)
