from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "reports" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
MODELS_DIR = ROOT_DIR / "models"

DATASET_FILENAME = "creditcard_clean.csv"
KAGGLE_DATASET_FILENAME = "creditcard.csv"
DATASET_SLUG = "mlg-ulb/creditcardfraud"
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
DECISION_THRESHOLD = 0.5
UNDERSAMPLING_RATIO = 0.5

TARGET_COLUMN = "Class"
NUMERIC_COLUMNS_TO_SCALE = ["Time", "Amount"]
FEATURE_COLUMNS = [
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
]
