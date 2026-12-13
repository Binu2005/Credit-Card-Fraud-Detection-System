from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_SEED, TARGET_COLUMN, TEST_SIZE


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def remove_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Expected target column {TARGET_COLUMN!r}.")
    return frame.drop_duplicates().reset_index(drop=True)


def split_data(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> DataSplit:
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Expected target column {TARGET_COLUMN!r}.")
    if frame[TARGET_COLUMN].nunique() != 2:
        raise ValueError("The target column must contain exactly two classes.")

    X = frame.drop(columns=TARGET_COLUMN)
    y = frame[TARGET_COLUMN].astype("int8")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return DataSplit(X_train, X_test, y_train, y_test)
