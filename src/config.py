from pathlib import Path

# ============================================================
# Project Path
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ============================================================
# Dataset
# ============================================================

# Data Directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MOVIES = RAW_DATA_DIR/"movies.csv"
RATINGS = RAW_DATA_DIR/"ratings.csv"
TAGS = RAW_DATA_DIR/"tags.csv"
LINKS = RAW_DATA_DIR / "links.csv"
LINKS_PARQUET = PROCESSED_DATA_DIR / "links.parquet"

# ============================================================
# Model
# ============================================================

MODEL_DIR = BASE_DIR/"models"

# ============================================================

# Collaborative Filtering Parameters
CF_TOP_K = 50
CF_CANDIDATES = 200
CF_LAMBDA = 2

# ============================================================

# Content-Based Filtering Parameters
CBF_CANDIDATES = 100
RELEVANT_RATING_THRESHOLD = 4.0

# ============================================================

# Hybrid Model Parameters
HYBRID_ALPHA = 0.75

# ============================================================

# Recommendation Parameters
TOP_N_RECOMMENDATIONS = 10

# ============================================================

# Evaluation Parameters
EVALUATION_K = 10
RELEVANT_RATING_THRESHOLD = 4.0
RANDOM_STATE = 42

# ============================================================

# Directory Creation
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)