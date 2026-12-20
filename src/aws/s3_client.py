
import json
import boto3
from pathlib import Path

s3_client = boto3.client("s3")


def upload_file(local_path: str, bucket: str, s3_key: str):
    """Upload a local file to S3."""
    s3_client.upload_file(local_path, bucket, s3_key)
    return s3_key


def download_file(bucket: str, s3_key: str, local_path: str):
    """Download an S3 object to a local file."""
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    s3_client.download_file(bucket, s3_key, local_path)
    return local_path


def upload_json(data: dict, bucket: str, s3_key: str):
    """Serialize a Python dictionary and save it as JSON in S3."""
    s3_client.put_object(
        Bucket=bucket,
        Key=s3_key,
        Body=json.dumps(data, indent=2, default=str),
        ContentType="application/json"
    )
    return s3_key
