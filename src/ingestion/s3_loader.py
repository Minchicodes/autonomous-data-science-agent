
import tempfile
from pathlib import Path

import pandas as pd

from src.aws.s3_client import download_file
from src.ingestion.loader import load_dataset


def load_dataset_from_s3(
    bucket: str,
    s3_key: str
) -> pd.DataFrame:
    """
    Download a CSV from S3 and load it into a Pandas DataFrame.
    """

    if not s3_key.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported.")

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = Path(temp_dir) / "dataset.csv"

        download_file(
            bucket=bucket,
            s3_key=s3_key,
            local_path=str(local_path)
        )

        return load_dataset(local_path)
