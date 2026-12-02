
from pathlib import Path

import pandas as pd


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CSV dataset into a Pandas DataFrame.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "Only CSV files are supported."
        )

    try:
        df = pd.read_csv(file_path)

    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            encoding="latin-1"
        )

    if df.empty:
        raise ValueError(
            "The uploaded dataset is empty."
        )
    # Convert whitespace-only strings into missing values.
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    
    return df
