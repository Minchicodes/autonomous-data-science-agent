
import os

from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def create_structured_llm(schema):
    """
    Create a structured-output LLM with a configurable primary
    provider and an optional fallback provider.

    Supported providers: bedrock, gemini
    """

    provider = os.getenv("LLM_PROVIDER", "bedrock").lower()

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    bedrock_model = os.getenv(
        "BEDROCK_MODEL_ID",
        "amazon.nova-lite-v1:0"
    )

    bedrock_region = os.getenv(
        "AWS_REGION",
        "us-east-2"
    )

    gemini_model = os.getenv(
        "MODEL_NAME",
        "gemini-3.1-flash-lite"
    )

    if provider == "bedrock":
        primary = ChatBedrockConverse(
            model=bedrock_model,
            region_name=bedrock_region,
            temperature=0
        ).with_structured_output(
            schema,
            method="prompt_prefill"
        )

        # if gemini_api_key:
        #     fallback = ChatGoogleGenerativeAI(
        #         model=gemini_model,
        #         temperature=0,
        #         api_key=gemini_api_key
        #     ).with_structured_output(
        #         schema,
        #         method="json_schema"
        #     )

        #     return primary.with_fallbacks([fallback])

        return primary

    elif provider == "gemini":
        if not gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from environment."
            )

        primary = ChatGoogleGenerativeAI(
            model=gemini_model,
            temperature=0,
            api_key=gemini_api_key
        ).with_structured_output(
            schema,
            method="json_schema"
        )

        fallback = ChatBedrockConverse(
            model=bedrock_model,
            region_name=bedrock_region,
            temperature=0
        ).with_structured_output(
            schema,
            method="prompt_prefill"
        )

        return primary.with_fallbacks([fallback])

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. "
            "Choose 'bedrock' or 'gemini'."
        )
