
from pathlib import Path

from src.ingestion.loader import load_dataset
from src.ingestion.profiler import profile_dataset


DATA_PATH = Path("data/raw/telco_churn.csv")


def test_dataset_loading():

    df = load_dataset(DATA_PATH)

    assert not df.empty
    assert df.shape[0] > 0
    assert df.shape[1] > 0


def test_dataset_profiling():

    df = load_dataset(DATA_PATH)

    profile = profile_dataset(df)

    assert profile["row_count"] == len(df)
    assert profile["column_count"] == len(df.columns)

    assert "numerical_columns" in profile
    assert "categorical_columns" in profile
    assert "missing_values" in profile
    assert "duplicate_rows" in profile
