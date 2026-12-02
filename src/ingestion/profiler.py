
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Generate a structured profile of a dataset.
    """

    numerical_columns = (
        df.select_dtypes(include="number")
        .columns.tolist()
    )

    categorical_columns = (
        df.select_dtypes(
            include=["object", "category", "bool"]
        )
        .columns.tolist()
    )

    missing_values = df.isnull().sum()

    missing_percentage = (
        df.isnull().mean() * 100
    )

    numerical_summary = {}

    for column in numerical_columns:
        numerical_summary[column] = {
            "mean": float(df[column].mean()),
            "median": float(df[column].median()),
            "std": float(df[column].std()),
            "min": float(df[column].min()),
            "max": float(df[column].max())
        }

    categorical_summary = {}

    for column in categorical_columns:
        categorical_summary[column] = {
            "unique_values": int(df[column].nunique()),
            "top_values": (
                df[column]
                .value_counts()
                .head(5)
                .to_dict()
            )
        }

    profile = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),

        "columns": df.columns.tolist(),

        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },

        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,

        "missing_values": {
            column: int(value)
            for column, value in missing_values.items()
        },

        "missing_percentage": {
            column: round(float(value), 2)
            for column, value in missing_percentage.items()
        },

        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary
    }

    return profile
