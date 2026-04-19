"""Central project settings for the Steam user rating predictor.

Keep values that multiple files depend on here so the project is easier to tune,
debug, and rerun consistently from one place.
"""

from pathlib import Path

# ----------------------------
# Project folders
# ----------------------------
# These paths are built relative to this file so the project still works even if
# the notebook or terminal starts in a different working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# ----------------------------
# Data collection defaults
# ----------------------------
# The store-details and review endpoints are the main sources of features and target data.
# The app-list URL remains here for completeness, although collect_data.py currently defines
# its own public app-list endpoint directly.
STORE_APP_LIST_URL = "https://partner.steam-api.com/IStoreService/GetAppList/v1/"
STORE_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
REVIEWS_URL_TEMPLATE = "https://store.steampowered.com/appreviews/{appid}"

# These defaults are meant to be safe on an ordinary laptop or Colab CPU session.
DEFAULT_REQUEST_TIMEOUT = 30
DEFAULT_SLEEP_SECONDS = 0.5
DEFAULT_LANGUAGE = "english"
DEFAULT_REVIEW_LANGUAGE = "all"
DEFAULT_MAX_APPS = 2500
DEFAULT_RANDOM_SEED = 42

# ----------------------------
# Filtering / preprocessing
# ----------------------------
# We require at least a small number of reviews so the target is less noisy.
DEFAULT_MIN_TOTAL_REVIEWS = 20

# These values are useful if you later want to keep only the most common categories
# when building simplified feature sets.
DEFAULT_TOP_K_GENRES = 25
DEFAULT_TOP_K_CATEGORIES = 30
DEFAULT_TOP_K_DEVELOPERS = 40
DEFAULT_TOP_K_PUBLISHERS = 40

# ----------------------------
# Train / validation / test split
# ----------------------------
# Keep the split ratios in one place so every experiment uses the same partition sizes.
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# ----------------------------
# Model defaults
# ----------------------------
# These are intentionally moderate values so experiments finish in a reasonable time.
SHALLOW_TREE_MAX_DEPTH = 4
RANDOM_FOREST_N_ESTIMATORS = 300
BOOSTING_N_ESTIMATORS = 300


def ensure_directories() -> None:
    """Create the project folders needed by the pipeline.

    This lets collection, preprocessing, and training save files without each step
    needing to worry about whether the directory already exists.
    """
    for path in (DATA_DIR, RAW_DIR, PROCESSED_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
