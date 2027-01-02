"""Project-wide relative paths, canonical 0..7 class ordering, and dataset invariants."""

from pathlib import Path
from typing import Final

# Anchor all paths to the repository root so scripts run across Windows, Colab, and Kaggle.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
RAW_IMAGES_DIR: Final[Path] = RAW_DATA_DIR / "images"
RAW_MASKS_DIR: Final[Path] = RAW_DATA_DIR / "masks"
LABELS_CSV_PATH: Final[Path] = RAW_DATA_DIR / "labels.csv"

PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
EMBEDDINGS_DIR: Final[Path] = DATA_DIR / "embeddings"
ISIC320_EMBEDDINGS_DIR: Final[Path] = EMBEDDINGS_DIR / "isic320"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
APP_DIR: Final[Path] = PROJECT_ROOT / "app"

REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
FIGURES_DIR: Final[Path] = REPORTS_DIR / "figures"
TABLES_DIR: Final[Path] = REPORTS_DIR / "tables"
MODEL_CARD_DIR: Final[Path] = REPORTS_DIR / "model_card"
SLIDES_DIR: Final[Path] = REPORTS_DIR / "slides"

DEFAULT_SEED: Final[int] = 42
KAGGLE_DATASET_SLUG: Final[str] = "sudarsan007r/isic-2019-preprocessed-leakage-free-split"

# Fixed 0..7 class ordering shared by all models, logits, and app views.
CLASS_NAMES: Final[list[str]] = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
NUM_CLASSES: Final[int] = len(CLASS_NAMES)
CLASS_TO_IDX: Final[dict[str, int]] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Final[dict[int, str]] = dict(enumerate(CLASS_NAMES))

# AK is grouped with malignant classes because 5%-10% progress to invasive SCC.
REFERRAL_CLASSES: Final[tuple[str, ...]] = ("MEL", "BCC", "SCC", "AK")
BENIGN_CLASSES: Final[tuple[str, ...]] = ("NV", "BKL", "VASC", "DF")
REFERRAL_CLASS_INDICES: Final[tuple[int, ...]] = tuple(CLASS_TO_IDX[name] for name in REFERRAL_CLASSES)

LABELS_COLUMNS: Final[tuple[str, ...]] = (
    "image",
    "label",
    "split",
    "image_path",
    "mask_path",
    "lesion_id",
    "age_approx",
    "sex",
    "anatom_site_general",
)

SPLIT_NAMES: Final[tuple[str, ...]] = ("train", "val", "test")
EXPECTED_TOTAL_IMAGES: Final[int] = 25_331
EXPECTED_SPLIT_COUNTS: Final[dict[str, int]] = {
    "train": 20_308,
    "val": 2_448,
    "test": 2_575,
}
EXPECTED_CLASS_COUNTS: Final[dict[str, int]] = {
    "NV": 12_875,
    "MEL": 4_522,
    "BCC": 3_323,
    "BKL": 2_624,
    "AK": 867,
    "SCC": 628,
    "VASC": 253,
    "DF": 239,
}

IMAGE_SIZE: Final[tuple[int, int]] = (224, 224)
RAW_IMAGE_SIZE: Final[tuple[int, int]] = (320, 320)
RAW_IMAGE_EXT: Final[str] = ".png"
RAW_BUILD_MANIFEST_NAME: Final[str] = "build_manifest.json"
RAW_DATASET_FORMAT_ISIC_320: Final[str] = "isic_official_320"
ISIC_2019_TRAINING_ZIP_EXPECTED_BYTES: Final[int] = 9_771_618_190
IMAGE_CHANNELS: Final[int] = 3

# Only clinical attributes known at examination time may enter feature matrix X.
CLINICAL_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "age_approx",
    "sex",
    "anatom_site_general",
)
FORBIDDEN_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "lesion_id",
    "image",
    "image_path",
    "mask_path",
    "split",
    "label",
)

# Reject stringified placeholders from upstream .fillna() or .astype(str) calls.
FORBIDDEN_LESION_PLACEHOLDERS: Final[frozenset[str]] = frozenset(
    {"unknown", "unk", "nan", "none", "null", "na", "n/a", "missing"}
)

SINGLETON_CLUSTER_PREFIX: Final[str] = "singleton_"
LEAKY_CONTROL_PREFIX: Final[str] = "LEAKY_CONTROL_"
TARGET_REFERRAL_SENSITIVITY: Final[float] = 0.90
