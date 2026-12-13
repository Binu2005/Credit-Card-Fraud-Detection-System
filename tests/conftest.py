import pytest

from src.data import load_dataset
from src.preprocess import remove_duplicates


@pytest.fixture(scope="session")
def creditcard_frame():
    return remove_duplicates(load_dataset())
