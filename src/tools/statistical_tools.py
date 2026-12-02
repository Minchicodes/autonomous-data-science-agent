
import numpy as np
import pandas as pd

from scipy import stats


def _get_numeric_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return columns that contain usable numerical data.

    Also handles numeric values stored as strings,
    such as TotalCharges in the Telco dataset.
    """

    numeric_data = {}

    for column in df.columns:
        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Require at least one valid numerical value.
        if converted.notna().any():
            numeric_data[column] = converted

    return pd.DataFrame(numeric_data, index=df.index)


def missing_value_analysis(
    df: pd.DataFrame
) -> dict:
    """
    Analyze missing values in the dataset.
    """

    missing_count = df.isnull().sum()
    missing_percentage = df.isnull().mean() * 100

    results = {}

    for column in df.columns:
        results[column] = {
            "missing_count": int(missing_count[column]),
            "missing_percentage": round(
                float(missing_percentage[column]), 2
            )
        }

    return {
        "total_missing_values": int(missing_count.sum()),
        "columns_with_missing_values": int(
            (missing_count > 0).sum()
        ),
        "details": results
    }


def numerical_analysis(
    df: pd.DataFrame,
    columns: list[str] | None = None
) -> dict:
    """
    Calculate descriptive statistics for numerical columns.
    """

    numeric_df = _get_numeric_data(df)

    if columns is not None:
        invalid = [
            col for col in columns
            if col not in numeric_df.columns
        ]

        if invalid:
            raise ValueError(
                f"Invalid numerical columns: {invalid}"
            )

        numeric_df = numeric_df[columns]

    if numeric_df.empty:
        raise ValueError(
            "No numerical columns available."
        )

    summary = numeric_df.describe().to_dict()

    return {
        "columns_analyzed": numeric_df.columns.tolist(),
        "summary": summary
    }


def categorical_analysis(
    df: pd.DataFrame,
    column: str,
    top_n: int = 10
) -> dict:
    """
    Analyze the distribution of a categorical column.
    """

    if column not in df.columns:
        raise ValueError(
            f"Column not found: {column}"
        )

    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    value_counts = (
        df[column]
        .value_counts(dropna=False)
        .head(top_n)
    )

    percentages = (
        df[column]
        .value_counts(
            normalize=True,
            dropna=False
        )
        .head(top_n) * 100
    )

    distribution = {}

    for category, count in value_counts.items():
        key = str(category)

        distribution[key] = {
            "count": int(count),
            "percentage": round(
                float(percentages.loc[category]), 2
            )
        }

    return {
        "column": column,
        "unique_values": int(df[column].nunique()),
        "distribution": distribution
    }


def correlation_analysis(
    df: pd.DataFrame,
    method: str = "pearson"
) -> dict:
    """
    Calculate correlations between numerical columns.
    """

    if method not in ["pearson", "spearman", "kendall"]:
        raise ValueError(
            "Method must be pearson, spearman or kendall."
        )

    numeric_df = _get_numeric_data(df)

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation_matrix = numeric_df.corr(
        method=method
    )

    pairs = []

    for i, column_1 in enumerate(correlation_matrix.columns):
        for column_2 in correlation_matrix.columns[i + 1:]:

            value = correlation_matrix.loc[
                column_1, column_2
            ]

            if pd.notna(value):
                pairs.append({
                    "feature_1": column_1,
                    "feature_2": column_2,
                    "correlation": round(float(value), 4)
                })

    pairs.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    return {
        "method": method,
        "correlation_matrix": correlation_matrix.to_dict(),
        "strongest_relationships": pairs[:10]
    }


def hypothesis_testing(
    df: pd.DataFrame,
    group_column: str,
    value_column: str
) -> dict:
    """
    Perform an appropriate basic hypothesis test.

    Numeric outcome + two groups:
        Welch's independent two-sample t-test.

    Two categorical variables:
        Chi-square test of independence.
    """

    if group_column not in df.columns:
        raise ValueError(
            f"Column not found: {group_column}"
        )

    if value_column not in df.columns:
        raise ValueError(
            f"Column not found: {value_column}"
        )

    data = df[[group_column, value_column]].dropna()

    if data.empty:
        raise ValueError("No valid observations available.")

    numeric_value = pd.to_numeric(
        data[value_column],
        errors="coerce"
    )

    # Case 1: Numerical outcome compared across two groups.
    if numeric_value.notna().all():

        groups = data[group_column].unique()

        if len(groups) != 2:
            raise ValueError(
                "Welch's t-test requires exactly two groups."
            )

        group_1 = numeric_value[
            data[group_column] == groups[0]
        ]

        group_2 = numeric_value[
            data[group_column] == groups[1]
        ]

        if min(len(group_1), len(group_2)) < 2:
            raise ValueError(
                "Each group must contain at least two observations."
            )

        statistic, p_value = stats.ttest_ind(
            group_1,
            group_2,
            equal_var=False
        )

        return {
            "test": "Welch's independent t-test",
            "group_column": group_column,
            "value_column": value_column,
            "groups": {
                str(groups[0]): {
                    "count": int(len(group_1)),
                    "mean": float(group_1.mean())
                },
                str(groups[1]): {
                    "count": int(len(group_2)),
                    "mean": float(group_2.mean())
                }
            },
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant_at_0_05": bool(p_value < 0.05)
        }

    # Case 2: Two categorical variables.
    contingency_table = pd.crosstab(
        data[group_column],
        data[value_column]
    )

    if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
        raise ValueError(
            "Chi-square testing requires at least two "
            "categories in each variable."
        )

    statistic, p_value, dof, expected = (
        stats.chi2_contingency(contingency_table)
    )

    return {
        "test": "Chi-square test of independence",
        "group_column": group_column,
        "value_column": value_column,
        "statistic": float(statistic),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "significant_at_0_05": bool(p_value < 0.05),
        "contingency_table": contingency_table.to_dict(),
        "minimum_expected_frequency": float(expected.min())
    }


def outlier_analysis(
    df: pd.DataFrame,
    columns: list[str] | None = None
) -> dict:
    """
    Detect potential outliers using the IQR method.
    """

    numeric_df = _get_numeric_data(df)

    if columns is not None:
        invalid = [
            col for col in columns
            if col not in numeric_df.columns
        ]

        if invalid:
            raise ValueError(
                f"Invalid numerical columns: {invalid}"
            )

        numeric_df = numeric_df[columns]

    results = {}

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = series[
            (series < lower_bound) |
            (series > upper_bound)
        ]

        results[column] = {
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "outlier_count": int(len(outliers)),
            "outlier_percentage": round(
                float(len(outliers) / len(series) * 100),
                2
            )
        }

    return results
