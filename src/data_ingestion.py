import pandas as pd


def load_data(file_path) -> pd.DataFrame:
    """Loads the Excel dataset from the given path."""
    data = pd.read_excel(file_path)
    return data


def inspect_data(data: pd.DataFrame) -> None:
    """Prints basic info, head, and missing value counts."""
    print("Initial Data Info:")
    print(data.info())
    print("\nFirst 5 rows of the data:")
    print(data.head())
    print("\nMissing values per column:")
    print(data.isnull().sum())
