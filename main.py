
from src.ingestion.loader import load_dataset
from src.ingestion.profiler import profile_dataset


file_path = "data/raw/telco_churn.csv"

df = load_dataset(file_path)

profile = profile_dataset(df)

print("\nDATASET PROFILE")
print("========================")

print("Rows:", profile["row_count"])
print("Columns:", profile["column_count"])

print("\nNumerical columns:")
print(profile["numerical_columns"])

print("\nCategorical columns:")
print(profile["categorical_columns"])

print("\nMissing values:")
print(profile["missing_values"])

print("\nDuplicate rows:")
print(profile["duplicate_rows"])

print("\nNumerical summary:")
for column, stats in profile["numerical_summary"].items():
    print(column, stats)
