# src/data_loader.py
import pandas as pd
from .preprocess import preprocess_df


def load_data(path: str = "data/student_data.csv") -> pd.DataFrame:
    """Load CSV and return preprocessed DataFrame."""
    df = pd.read_csv(path)
    df = preprocess_df(df)
    return df
