import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from src.config import DATASET_FILENAME, NUMERIC_COLUMNS_TO_SCALE, ROOT_DIR
from src.data import load_dataset
from src.models import build_pipeline
from src.preprocess import remove_duplicates, split_data


def test_loader_prefers_project_root_cleaned_dataset(monkeypatch, tmp_path):
    expected = pd.read_csv(ROOT_DIR / DATASET_FILENAME)
    monkeypatch.setattr("src.data.RAW_DATA_DIR", tmp_path)
    frame = load_dataset()
    assert_frame_equal(frame, expected)


def test_duplicate_removal_returns_unique_rows(creditcard_frame):
    duplicate_rows = pd.concat(
        [creditcard_frame.iloc[:5], creditcard_frame.iloc[:5]],
        ignore_index=True,
    )
    cleaned = remove_duplicates(duplicate_rows)
    assert not cleaned.duplicated().any()
    assert len(cleaned) == 5


def test_split_is_stratified_and_repeatable(creditcard_frame):
    first = split_data(creditcard_frame)
    second = split_data(creditcard_frame)
    assert_frame_equal(first.X_train, second.X_train)
    assert_frame_equal(first.X_test, second.X_test)
    assert_series_equal(first.y_train, second.y_train)
    assert_series_equal(first.y_test, second.y_test)
    assert abs(first.y_train.mean() - first.y_test.mean()) < 0.001


def test_scaling_uses_training_data_and_test_set_is_not_resampled(
    creditcard_frame,
):
    data_split = split_data(creditcard_frame)
    X_test_before = data_split.X_test.copy(deep=True)
    y_test_before = data_split.y_test.copy(deep=True)
    pipeline = build_pipeline("Logistic Regression")
    pipeline.fit(data_split.X_train, data_split.y_train)

    scaler = pipeline.named_steps["preprocessor"].named_transformers_[
        "scale_time_amount"
    ]
    expected_training_mean = data_split.X_train[
        NUMERIC_COLUMNS_TO_SCALE
    ].mean().to_numpy()
    assert scaler.mean_ == pytest.approx(expected_training_mean)
    full_data_mean = creditcard_frame[
        NUMERIC_COLUMNS_TO_SCALE
    ].mean().to_numpy()
    assert scaler.mean_ == pytest.approx(expected_training_mean)
    assert not np.allclose(scaler.mean_, full_data_mean)

    sampler = pipeline.named_steps["sampler"]
    assert sampler.sample_indices_.max() < len(data_split.X_train)
    assert len(sampler.sample_indices_) < len(data_split.X_train)
    assert_frame_equal(data_split.X_test, X_test_before)
    assert_series_equal(data_split.y_test, y_test_before)
