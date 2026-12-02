
import json
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents.planner import AnalysisStep

load_dotenv()


class EvaluationDecision(BaseModel):
    sufficient: bool = Field(
        description="Whether the analysis results adequately answer the user's question."
    )

    assessment: str = Field(
        description="Explanation of the quality and completeness of the analysis."
    )

    gaps: list[str] = Field(
        default_factory=list,
        description="Important unanswered questions or missing analyses."
    )

    additional_steps: list[AnalysisStep] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Additional analyses required to address the identified gaps. "
            "Must be empty if the existing evidence is sufficient."
        ),
    )


def create_evaluator_model():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from environment.")

    model_name = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite")

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        api_key=api_key,
    )

    return llm.with_structured_output(
        EvaluationDecision,
        method="json_schema",
    )


def evaluate_analysis(
    user_question: str,
    analysis_plan: dict,
    execution_results: list[dict],
) -> EvaluationDecision:

    evaluator = create_evaluator_model()

    available_tools = {
        "missing_value_analysis": "Detect missing values.",
        "numerical_analysis": "Calculate descriptive statistics.",
        "categorical_analysis": "Analyze category frequencies.",
        "correlation_analysis": "Analyze numerical correlations.",
        "hypothesis_testing": (
            "Test numerical or categorical associations "
            "between two columns."
        ),
        "outlier_analysis": "Detect numerical outliers using IQR.",
    }

    prompt = f"""
You are an expert data science evaluation agent.

Your responsibility is to determine whether the executed
analysis adequately answers the original business question.

USER QUESTION:
{user_question}

ORIGINAL ANALYSIS PLAN:
{json.dumps(analysis_plan, default=str, indent=2)}

EXECUTION RESULTS:
{json.dumps(execution_results, default=str, indent=2)}

AVAILABLE TOOLS:
{json.dumps(available_tools, indent=2)}

EVALUATION GUIDELINES:

1. Evaluate the actual results, not just whether tools executed.
2. Check whether the original business question was answered.
3. Identify important missing analyses or unanswered questions.
4. Consider failed tool executions and data-quality limitations.
5. Distinguish statistical significance from practical importance.
6. Never claim that an association proves causation.
7. Do not request analyses that have already been completed
   with the same tool and arguments.
8. Use only the available tools and actual dataset columns.
9. Do not invent results or columns.
10. If the available evidence is sufficient, set sufficient=True
    and return an empty additional_steps list.
11. If additional analysis is genuinely necessary, set
    sufficient=False and provide only the most relevant
    additional steps.
12. Request no more than 4 additional steps.
13. Do not request machine learning tools because they are
    not currently available.

Be critical but practical. Do not request extra analysis
merely for the sake of doing more analysis.

Return your structured evaluation now.
"""

    return evaluator.invoke(prompt)
