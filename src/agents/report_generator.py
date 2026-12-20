
import json
import os


from pydantic import BaseModel, Field


from src.llm.llm_factory import create_structured_llm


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
    return create_structured_llm(AnalysisReport)


def generate_analysis_report(
    user_question: str,
    execution_results: list[dict],
    evaluation: dict,
) -> AnalysisReport:

    model = create_report_model()
    segment_churn_rates = calculate_segment_churn_rates(
    execution_results
)
    verified_statistics = build_verified_statistics(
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

VERIFIED STATISTICS:
{verified_statistics}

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

22. Treat VERIFIED STATISTICS as the authoritative numerical
    source. Do not reproduce approximate or conflicting values.

23. The final report must include the VERIFIED STATISTICS
    section verbatim. Do not paraphrase or modify it.

24. Use association-based language. Avoid causal claims.


Write for a business audience. Be specific, concise and evidence-based.

Return the structured report now.
"""

    report = model.invoke(prompt)

    verified_statistics = build_verified_statistics(
        execution_results
    )

    return report.model_copy(
        update={
            "conclusion": (
                report.conclusion
                + "\n\n"
                + verified_statistics
            )
        }
    )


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
    Calculate churn rates deterministically from chi-square
    contingency tables.

    Supports both orientations:
      1. {churn_status: {segment: count}}
      2. {segment: {churn_status: count}}
    """

    segment_rates = []

    churn_yes_labels = {"yes", "true", "1", "churned"}
    churn_no_labels = {"no", "false", "0", "not churned"}

    for item in execution_results:
        if item.get("status") != "success":
            continue

        result = item.get("result", {})

        if result.get("test") != "Chi-square test of independence":
            continue

        if str(result.get("value_column", "")).lower() != "churn":
            continue

        table = result.get("contingency_table", {})

        if not isinstance(table, dict) or not table:
            continue

        outer_labels = {
            str(label).strip().lower(): label
            for label in table.keys()
        }

        # Orientation 1: churn status is the outer dictionary.
        if (
            any(label in churn_yes_labels for label in outer_labels)
            and any(label in churn_no_labels for label in outer_labels)
        ):
            yes_label = next(
                original
                for normalized, original in outer_labels.items()
                if normalized in churn_yes_labels
            )

            no_label = next(
                original
                for normalized, original in outer_labels.items()
                if normalized in churn_no_labels
            )

            yes_counts = table[yes_label]
            no_counts = table[no_label]

            if not isinstance(yes_counts, dict) or not isinstance(no_counts, dict):
                continue

            categories = set(yes_counts) | set(no_counts)

            for category in categories:
                churned = int(yes_counts.get(category, 0))
                not_churned = int(no_counts.get(category, 0))
                total = churned + not_churned

                if total == 0:
                    continue

                segment_rates.append({
                    "variable": result.get("group_column"),
                    "category": str(category),
                    "churned_customers": churned,
                    "total_customers": total,
                    "churn_rate": round(churned / total * 100, 2),
                })

        else:
            # Orientation 2: segment is the outer dictionary.
            for category, counts in table.items():
                if not isinstance(counts, dict):
                    continue

                normalized_labels = {
                    str(label).strip().lower(): label
                    for label in counts.keys()
                }

                yes_label = next(
                    (
                        original
                        for normalized, original in normalized_labels.items()
                        if normalized in churn_yes_labels
                    ),
                    None,
                )

                no_label = next(
                    (
                        original
                        for normalized, original in normalized_labels.items()
                        if normalized in churn_no_labels
                    ),
                    None,
                )

                if yes_label is None or no_label is None:
                    continue

                churned = int(counts.get(yes_label, 0))
                not_churned = int(counts.get(no_label, 0))
                total = churned + not_churned

                if total == 0:
                    continue

                segment_rates.append({
                    "variable": result.get("group_column"),
                    "category": str(category),
                    "churned_customers": churned,
                    "total_customers": total,
                    "churn_rate": round(churned / total * 100, 2),
                })

    return segment_rates


def build_verified_statistics(execution_results: list[dict]) -> str:
    """
    Build a deterministic statistics section from successful
    execution results. These values are sourced directly from
    Python statistical calculations, not LLM-generated text.
    """

    lines = ["## Verified Statistical Results"]

    for item in execution_results:
        if item.get("status") != "success":
            continue

        result = item.get("result", {})
        test = result.get("test", "")

        if test == "Chi-square test of independence":
            if str(result.get("value_column", "")).lower() != "churn":
                continue

            lines.append(
                f"\n### Churn by {result.get('group_column', 'category')}"
            )

            lines.append(
                f"- Test: {test}"
            )
            lines.append(
                f"- Chi-square statistic: {result['statistic']:.3f}"
            )
            lines.append(
                f"- Degrees of freedom: {result['degrees_of_freedom']}"
            )
            lines.append(
                f"- p-value: {result['p_value']:.3e}"
            )

        elif test == "Welch's ANOVA":
            lines.append(
                f"\n### {result.get('value_column', 'Numerical variable')} "
                f"by {result.get('group_column', 'category')}"
            )

            lines.append(
                f"- Test: {test}"
            )
            lines.append(
                f"- F-statistic: {result['statistic']:.3f}"
            )

            p_value = result["p_value"]

            if p_value == 0:
                p_text = "< numerical reporting precision"
            else:
                p_text = f"{p_value:.3e}"

            lines.append(f"- p-value: {p_text}")

            for group, stats in result.get("groups", {}).items():
                lines.append(
                    f"- {group}: mean = {stats['mean']:.2f}, "
                    f"count = {stats['count']}"
                )

    segment_rates = calculate_segment_churn_rates(
        execution_results
    )

    if segment_rates:
        lines.append("\n### Exact Segment Churn Rates")

        for segment in segment_rates:
            lines.append(
                f"- {segment['category']}: "
                f"{segment['churn_rate']:.2f}% "
                f"({segment['churned_customers']}/"
                f"{segment['total_customers']} customers)"
            )

    return "\n".join(lines)
