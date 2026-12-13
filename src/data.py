import os
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_FILENAME,
    DATASET_SLUG,
    KAGGLE_DATASET_FILENAME,
    RAW_DATA_DIR,
    ROOT_DIR,
)

MANUAL_DOWNLOAD_URL = (
    "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
)


def _has_kaggle_credentials() -> bool:
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    credential_env = (
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "KAGGLE_API_TOKEN",
    )
    return kaggle_config.is_file() or any(os.getenv(key) for key in credential_env)


def _download_from_kaggle(raw_data_dir: Path) -> Path:
    if not _has_kaggle_credentials():
        instructions = (
            "Kaggle credentials were not found. Download the dataset manually:\n"
            f"1. Open {MANUAL_DOWNLOAD_URL} and select Download.\n"
            "2. Extract creditcard.csv from the downloaded archive.\n"
            f"3. Save it as {raw_data_dir / KAGGLE_DATASET_FILENAME}."
        )
        print(instructions)
        raise FileNotFoundError(instructions)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:
        raise RuntimeError(
            "Kaggle credentials were found, but the Kaggle package is unavailable. "
            "Install the pinned dependencies with `pip install -r requirements.txt`."
        ) from error

    raw_data_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        DATASET_SLUG,
        path=str(raw_data_dir),
        unzip=True,
    )
    dataset_path = raw_data_dir / KAGGLE_DATASET_FILENAME
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Kaggle download completed but {dataset_path} was not created."
        )
    return dataset_path


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    if path is not None:
        dataset_path = path
        if not dataset_path.is_file():
            dataset_path = _download_from_kaggle(dataset_path.parent)
    else:
        cleaned_paths = (
            ROOT_DIR / DATASET_FILENAME,
            RAW_DATA_DIR / DATASET_FILENAME,
        )
        original_path = RAW_DATA_DIR / KAGGLE_DATASET_FILENAME
        cleaned_path = next(
            (candidate for candidate in cleaned_paths if candidate.is_file()),
            None,
        )
        if cleaned_path is not None:
            dataset_path = cleaned_path
        elif original_path.is_file():
            dataset_path = original_path
        else:
            dataset_path = _download_from_kaggle(RAW_DATA_DIR)
    frame = pd.read_csv(dataset_path)
    expected_columns = {"Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"}
    missing_columns = expected_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )
    return frame
