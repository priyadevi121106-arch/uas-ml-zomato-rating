from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
PRESENTATION_DIR = BASE_DIR / "presentation"

DATASET_FILE = DATA_DIR / "zomato_restaurants.csv"
PIPELINE_PATH = ARTIFACTS_DIR / "zomato_rf_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SAMPLES_PATH = ARTIFACTS_DIR / "sample_predictions.csv"

TARGET_COL = "rate (out of 5)"
NUMERIC_FEATURES = ["avg cost (two people)", "num of ratings"]
BINARY_FEATURES = ["online_order", "table booking"]
FEATURE_COLS = NUMERIC_FEATURES + BINARY_FEATURES
