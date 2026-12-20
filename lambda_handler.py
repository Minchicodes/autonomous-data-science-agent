
import json
import os
import traceback

from src.agents.workflow import build_workflow


DEFAULT_BUCKET = os.getenv(
    "DATASET_BUCKET",
    "autonomous-ds-agent-storage-2026"
)


def lambda_handler(event, context):
    """
    Execute the LangGraph data science workflow using
    a dataset already stored in S3.
    """

    try:
        # Support both direct Lambda invocation and
        # API Gateway-style requests.
        if isinstance(event.get("body"), str):
            request = json.loads(event["body"])
        elif isinstance(event.get("body"), dict):
            request = event["body"]
        else:
            request = event

        user_question = request.get("user_question", "").strip()
        dataset_s3_key = request.get("dataset_s3_key", "")
        dataset_bucket = request.get(
            "dataset_bucket",
            DEFAULT_BUCKET
        )

        if not user_question:
            raise ValueError("user_question is required.")

        if not dataset_s3_key:
            raise ValueError("dataset_s3_key is required.")

        # Build the existing LangGraph workflow.
        agent = build_workflow()

        # Use the same state structure as Streamlit.
        initial_state = {
            "user_question": user_question,
            "dataset_path": None,
            "dataset_s3_key": dataset_s3_key,
            "dataset_bucket": dataset_bucket,
            "dataset_profile": {},
            "analysis_plan": {},
            "pending_steps": [],
            "execution_results": [],
            "evaluation": {},
            "evaluation_round": 0,
            "status": "not_started",
            "final_report": "",
            "charts": [],
        }

        # Execute the complete workflow.
        result = agent.invoke(initial_state)

        response = {
            "status": result["status"],
            "evaluation_round": result["evaluation_round"],
            "analysis_plan": result["analysis_plan"],
            "execution_results": result["execution_results"],
            "evaluation": result["evaluation"],
            "final_report": result["final_report"],
            "charts": result["charts"],
        }

        return {
            "statusCode": 200,
            "body": json.dumps(response, default=str)
        }

    except Exception as error:
        print(f"Lambda execution failed: {error}")
        traceback.print_exc()

        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": "Analysis execution failed.",
                "details": str(error)
            })
        }
