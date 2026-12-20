
from typing import Any


def _find_churn_label(labels):
    """Find the category representing churn."""
    for label in labels:
        if str(label).strip().lower() in {
            "yes", "true", "1", "churned"
        }:
            return label
    return None


def generate_chart_specs(
    execution_results: list[dict],
) -> list[dict]:
    """
    Generate JSON-serializable chart specifications
    from successful statistical analysis results.
    """

    charts = []

    for item in execution_results:

        if item.get("status") != "success":
            continue

        result = item.get("result", {})
        tool_name = item.get("tool_name")
        arguments = item.get("arguments", {})

        # ------------------------------------------
        # Categorical variable vs churn
        # ------------------------------------------

        if tool_name == "hypothesis_testing":

            test_name = str(result.get("test", "")).lower()

            if "chi-square" not in test_name:
                continue

            table = result.get("contingency_table", {})

            if not isinstance(table, dict) or not table:
                continue

            group_column = arguments.get(
                "group_column",
                result.get("group_column", "Category"),
            )

            target_column = arguments.get(
                "value_column",
                result.get("value_column", "Target"),
            )

            # This chart currently focuses on churn.
            if str(target_column).lower() != "churn":
                continue

            
            # Support both possible contingency-table orientations.
            churn_label = _find_churn_label(table.keys())

            if churn_label is not None:
                # Structure: {churn_label: {group: count}}
                group_counts = table[churn_label]

            else:
                # Structure: {group: {churn_label: count}}
                first_row = next(iter(table.values()))

                if not isinstance(first_row, dict):
                    continue

                churn_label = _find_churn_label(first_row.keys())

                if churn_label is None:
                    continue

                group_counts = {
                    category: counts.get(churn_label, 0)
                    for category, counts in table.items()
                    if isinstance(counts, dict)
                }

            # Calculate total observations per group.
            categories = []
            churn_rates = []

            for category, churned in group_counts.items():
                if churn_label in table:
                    counts = table
                    total = sum(
                        counts.get(label, {}).get(category, 0)
                        for label in counts
                        if isinstance(counts.get(label), dict)
                    )
                else:
                    counts = table.get(category, {})
                    total = sum(counts.values())

                if total == 0:
                    continue

                categories.append(str(category))
                churn_rates.append(
                    round(churned / total * 100, 2)
                )

            if not categories:
                continue


            p_value = result.get("p_value")

            if p_value is None:
                significance = "Significance not available"
            elif p_value < 0.05:
                significance = (
                    f"Statistically significant (p = {p_value:.3e})"
                )
            else:
                significance = (
                    f"Not statistically significant "
                    f"(p = {p_value:.3e})"
                )

            charts.append({
                "kind": "bar",
                "title": f"Churn Rate by {group_column}",
                "x": categories,
                "y": churn_rates,
                "x_label": group_column,
                "y_label": "Churn Rate (%)",
                "annotation": significance,
            })

        # ------------------------------------------
        # Numerical correlation heatmap
        # ------------------------------------------

        elif tool_name == "correlation_analysis":

            matrix = (
                result.get("correlation_matrix")
                or result.get("correlation")
            )

            if not isinstance(matrix, dict) or not matrix:
                continue

            columns = list(matrix.keys())

            try:
                values = [
                    [matrix[row][column] for column in columns]
                    for row in columns
                ]
            except (KeyError, TypeError):
                continue

            charts.append({
                "kind": "heatmap",
                "title": "Correlation Between Numerical Variables",
                "x": columns,
                "y": columns,
                "z": values,
            })

    return charts
