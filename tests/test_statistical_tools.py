
from src.ingestion.loader import load_dataset

from src.tools.statistical_tools import (
    missing_value_analysis,
    numerical_analysis,
    categorical_analysis,
    correlation_analysis,
    hypothesis_testing,
    outlier_analysis
)


DATA_PATH = "data/raw/telco_churn.csv"


def get_dataset():
    return load_dataset(DATA_PATH)


def test_missing_value_analysis():

    df = get_dataset()

    result = missing_value_analysis(df)

    assert "total_missing_values" in result
    assert "details" in result


def test_numerical_analysis():

    df = get_dataset()

    result = numerical_analysis(df)

    assert "tenure" in result["columns_analyzed"]
    assert "MonthlyCharges" in result["columns_analyzed"]


def test_categorical_analysis():

    df = get_dataset()

    result = categorical_analysis(
        df,
        column="Contract"
    )

    assert result["column"] == "Contract"
    assert result["unique_values"] > 0
    assert "distribution" in result


def test_correlation_analysis():

    df = get_dataset()

    result = correlation_analysis(df)

    assert result["method"] == "pearson"
    assert len(result["strongest_relationships"]) > 0


def test_hypothesis_testing():

    df = get_dataset()

    result = hypothesis_testing(
        df,
        group_column="Churn",
        value_column="MonthlyCharges"
    )

    assert result["test"] == "Welch's independent t-test"
    assert 0 <= result["p_value"] <= 1


def test_outlier_analysis():

    df = get_dataset()

    result = outlier_analysis(
        df,
        columns=["tenure", "MonthlyCharges"]
    )

    assert "tenure" in result
    assert "MonthlyCharges" in result
    assert result["tenure"]["outlier_count"] >= 0
