
import json
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


class KeyFinding(BaseModel):
    finding: str
    evidence: str
    interpretation: str
    source_steps: list[int] = Field(default_factory=list)


class BusinessRecommendation(BaseModel):
    recommendation: str
    rationale: str
    supporting_finding: str


class AnalysisReport(BaseModel):
    title: str
    executive_summary: str
    key_findings: list[KeyFinding]
    data_quality_observations: list[str]
    business_recommendations: list[BusinessRecommendation]
    limitations: list[str]
    conclusion: str


def create_report_model():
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
        AnalysisReport,
        method="json_schema",
    )


def generate_analysis_report(
    user_question: str,
    execution_results: list[dict],
    evaluation: dict,
) -> AnalysisReport:

    model = create_report_model()
    segment_churn_rates = calculate_segment_churn_rates(
    execution_results
)
    prompt = f"""
You are a senior data scientist preparing a business-facing
analytical report.

ORIGINAL BUSINESS QUESTION:
{user_question}

EXECUTION RESULTS:
{json.dumps(execution_results, indent=2, default=str)}

EVALUATOR ASSESSMENT:
{json.dumps(evaluation, indent=2, default=str)}

SEGMENT CHURN RATES:
{json.dumps(segment_churn_rates, indent=2)}

REPORT REQUIREMENTS:

1. Write a clear executive summary answering the business question.

2. Include the most important numerical and categorical findings.

3. For every key finding:
   - Explain what was observed.
   - Include the supporting statistical evidence.
   - Explain its business relevance.
   - Reference the execution step numbers supporting it.

4. Report actual values from the execution results.
   Never invent statistics, percentages, p-values, or sample sizes.

5. Distinguish statistical significance from practical importance.

6. For categorical variables, interpret the contingency tables
   carefully. Calculate category churn rates only when the
   necessary counts are present in the results.

7. For numerical variables, explain group differences using
   the reported group means and test results.

8. Mention missing values and failed analyses where relevant.

9. Provide practical business recommendations based on
   observed findings. Clearly distinguish recommendations
   from proven causal conclusions.

10. Do not claim that correlation or hypothesis testing
    establishes causation.

11. Mention that the analysis is primarily bivariate and
    does not establish independent predictive effects.

12. Do not recommend a specific intervention as guaranteed
    to reduce churn.

13. If the evaluator identified unresolved gaps, include them
    in the limitations.

14. If execution results are incomplete, explicitly disclose this.

15. For categorical variables, prioritize churn rates
    within each category rather than raw churn counts.

16. Use the provided SEGMENT CHURN RATES exactly.
    Do not recalculate or invent these values.

17. Include exact p-values where available.
    Use scientific notation for very small values.

18. Include relevant numerical correlations from the
    correlation analysis, but distinguish them from
    direct associations with churn.

19. Do not interpret differences in group means as
    individual customer churn probabilities.

20. Recommendations must be framed as actions to investigate
    or evaluate, not as proven solutions.

21. Do not claim that a payment method, service type,
    or pricing difference causes churn without additional
    supporting evidence.

Write for a business audience. Be specific, concise and evidence-based.

Return the structured report now.
"""

    return model.invoke(prompt)


def format_report(report: AnalysisReport) -> str:
    """Convert the structured report into readable Markdown."""

    sections = [
        f"# {report.title}",
        "## Executive Summary",
        report.executive_summary,
        "## Key Findings",
    ]

    for index, finding in enumerate(report.key_findings, start=1):
        sections.extend([
            f"### {index}. {finding.finding}",
            f"**Evidence:** {finding.evidence}",
            f"**Interpretation:** {finding.interpretation}",
            f"**Source steps:** {finding.source_steps}",
        ])

    sections.append("## Data Quality Observations")

    sections.extend(
        f"- {item}"
        for item in report.data_quality_observations
    )

    sections.append("## Business Recommendations")

    for index, item in enumerate(
        report.business_recommendations, start=1
    ):
        sections.extend([
            f"### {index}. {item.recommendation}",
            f"**Rationale:** {item.rationale}",
            f"**Supporting finding:** {item.supporting_finding}",
        ])

    sections.append("## Limitations")

    sections.extend(
        f"- {item}"
        for item in report.limitations
    )

    sections.extend([
        "## Conclusion",
        report.conclusion,
    ])

    return "\n\n".join(sections)


def calculate_segment_churn_rates(execution_results):
    """
    Calculate churn rates from categorical hypothesis-test
    contingency tables. Uses Python for deterministic calculations.
    """

    segment_rates = []

    for item in execution_results:
        if item["status"] != "success":
            continue

        result = item.get("result", {})

        if result.get("test") != "Chi-square test of independence":
            continue

        table = result.get("contingency_table", {})

        for category, counts in table.items():
            churned = counts.get("Yes", 0)
            total = sum(counts.values())

            if total == 0:
                continue

            segment_rates.append({
                "variable": result["value_column"],
                "category": category,
                "churned_customers": churned,
                "total_customers": total,
                "churn_rate": round(churned / total * 100, 2),
            })

    return segment_rates
