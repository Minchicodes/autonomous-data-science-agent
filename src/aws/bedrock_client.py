
import boto3
from botocore.exceptions import ClientError

REGION = "us-east-2"
MODEL_ID = "amazon.nova-lite-v1:0"

bedrock_client = boto3.client(
    service_name="bedrock-runtime",
    region_name=REGION
)


def invoke_bedrock(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 1000,
    temperature: float = 0.2
) -> str:
    """Send a prompt to Amazon Bedrock and return the model response."""

    messages = [
        {
            "role": "user",
            "content": [{"text": prompt}]
        }
    ]

    request = {
        "modelId": MODEL_ID,
        "messages": messages,
        "inferenceConfig": {
            "maxTokens": max_tokens,
            "temperature": temperature
        }
    }

    if system_prompt:
        request["system"] = [{"text": system_prompt}]

    try:
        response = bedrock_client.converse(**request)

        content = response["output"]["message"]["content"]

        return "\n".join(
            block["text"]
            for block in content
            if "text" in block
        )

    except ClientError as error:
        raise RuntimeError(
            f"Bedrock invocation failed: {error}"
        ) from error
