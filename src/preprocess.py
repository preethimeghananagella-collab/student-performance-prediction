# src/preprocess.py
import pandas as pd


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """Simple preprocessing:
    - fill missing numeric values with median
    - ensure correct dtypes
    - keep only relevant columns
    """
    df = df.copy()

    # Expected columns: age, study_hours, previous_grade, absences, passed
    numeric_cols = ["age", "study_hours", "previous_grade", "absences"]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df[col].median()
        df[col] = df[col].fillna(median)

    # Ensure target exists
    if "passed" not in df.columns:
        # If not present, create placeholder 0
        df["passed"] = 0

    # Cast target to int
    df["passed"] = df["passed"].astype(int)

    return df[["age", "study_hours", "previous_grade", "absences", "passed"]]
