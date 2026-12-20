import json
import boto3

REGION = "us-east-2"
FUNCTION_NAME = "autonomous-ds-agent"

lambda_client = boto3.client(
    "lambda",
    region_name=REGION
)


def invoke_analysis(
    user_question: str,
    dataset_s3_key: str,
    dataset_bucket: str
) -> dict:

    payload = {
        "user_question": user_question,
        "dataset_s3_key": dataset_s3_key,
        "dataset_bucket": dataset_bucket
    }

    response = lambda_client.invoke(
        FunctionName=FUNCTION_NAME,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload)
    )

    result = json.loads(
        response["Payload"].read()
    )

    if response.get("FunctionError"):
        raise RuntimeError(
            f"Lambda execution failed: {result}"
        )

    if result.get("statusCode") != 200:
        raise RuntimeError(
            result.get("body", "Lambda execution failed.")
        )

    return json.loads(result["body"])