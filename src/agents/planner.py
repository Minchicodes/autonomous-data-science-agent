
from typing import Any, Literal

from pydantic import BaseModel, Field


import json
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


ToolName = Literal[
    "missing_value_analysis",
    "numerical_analysis",
    "categorical_analysis",
    "correlation_analysis",
    "hypothesis_testing",
    "outlier_analysis"
]


class AnalysisStep(BaseModel):
    step: int = Field(ge=1)

    objective: str

    tool_name: ToolName

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )


class AnalysisPlan(BaseModel):

    interpretation: str

    plan: list[AnalysisStep] = Field(
        min_length=1,
        max_length=8
    )

    final_deliverables: list[str]

    potential_limitations: list[str]

AVAILABLE_TOOLS = {
    "missing_value_analysis": {
        "description": "Analyze missing values across dataset columns.",
        "arguments": {}
    },

    "numerical_analysis": {
        "description": "Calculate descriptive statistics for numerical columns.",
        "arguments": {
            "columns": "Optional list of numerical columns."
        }
    },

    "categorical_analysis": {
        "description": "Analyze frequency distributions of categorical columns.",
        "arguments": {
            "column": "Required categorical column.",
            "top_n": "Optional number of categories to return."
        }
    },

    "correlation_analysis": {
        "description": "Calculate relationships between numerical variables.",
        "arguments": {
            "method": "pearson, spearman or kendall."
        }
    },

    "hypothesis_testing": {
        "description": "Test relationships between two groups or categorical variables.",
        "arguments": {
            "group_column": "First grouping variable.",
            "value_column": "Second variable or numerical outcome."
        }
    },

    "outlier_analysis": {
        "description": "Detect numerical outliers using the IQR method.",
        "arguments": {
            "columns": "Optional list of numerical columns."
        }
    }
}


def create_planner_model():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from environment."
        )

    model_name = os.getenv(
        "MODEL_NAME",
        "gemini-3.1-flash-lite"
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        api_key=api_key
    )

    return llm.with_structured_output(
        AnalysisPlan,
        method="json_schema"
    )


def create_analysis_plan(
    user_question: str,
    dataset_profile: dict
) -> AnalysisPlan:
    """
    Generate a dynamic analysis plan using Gemini.
    """

    planner = create_planner_model()

    prompt = f"""
You are an expert autonomous data science planner.

Your job is to understand the user's analytical objective
and create an appropriate analysis plan.

USER QUESTION:
{user_question}

DATASET PROFILE:
{json.dumps(dataset_profile, default=str)}

AVAILABLE TOOLS:
{json.dumps(AVAILABLE_TOOLS, indent=2)}


INSTRUCTIONS:

1. Understand the user's analytical objective and identify
   the target variable, if applicable.

2. Select only tools relevant to the user's question.

3. Use actual column names from the dataset profile.
   Never invent columns or tools.

4. For numerical features associated with a categorical
   target, generate a separate hypothesis-testing step
   for each relevant numerical feature.

5. For categorical features associated with a categorical
   target, generate a separate hypothesis-testing step
   for each relevant categorical feature.

6. Do not omit important features explicitly mentioned
   in the user's question.

7. The missing_value_analysis tool only detects missing
   values. It does not clean, impute or remove records.
   Never describe detection as remediation.

8. Correlation analysis should be used to examine
   relationships between numerical variables.
   Do not describe correlation as causation.

9. Select tools based on the dataset schema and
   analytical objective, not a fixed workflow.

10. Ensure every tool's arguments match its requirements.

11. Use a maximum of 8 analysis steps.
    Prioritize the most relevant analyses.

12. Do not request machine learning tools because
    they are not yet available.

13. If the requested analysis cannot be performed
    using available tools, explain the limitation.

14. Include meaningful deliverables and potential
    limitations in the final plan.

Create the analysis plan now.

"""

    result = planner.invoke(prompt)

    return result
