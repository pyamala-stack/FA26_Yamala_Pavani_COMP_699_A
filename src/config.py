
"""
Central configuration for the Comparative Study of Explainable AI
Models for Chest X-ray Classification.

This module contains project paths, dataset settings, preprocessing
configuration, model names, and experiment defaults.

Run commands from the project root directory.
"""

from pathlib import Path


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

# src/config.py -> src -> project root
ROOT = Path(__file__).resolve().parents[1]

# Backward-compatible project root name
PROJECT_ROOT = ROOT

# Main project directories
DATA_DIR = ROOT / "data"
SRC_DIR = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"

# Original dataset location (if retained)
DATA_ROOT = DATA_DIR / "lung_xray"

# Prepared dataset used for experiments
SPLIT_ROOT = DATA_DIR / "lung_xray_split_clean"

# Dataset split directories
TRAIN_DIR = SPLIT_ROOT / "train"
VAL_DIR = SPLIT_ROOT / "val"
TEST_DIR = SPLIT_ROOT / "test"

# Experiment output directories
OUTPUT_ROOT = OUTPUT_DIR / "experiments"
COMPARISON_OUTPUT_DIR = OUTPUT_DIR / "model_comparison"
ERROR_ANALYSIS_DIR = OUTPUT_DIR / "error_analysis"
FIGURES_DIR = OUTPUT_DIR / "figures"


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

CLASS_NAMES = [
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia",
]

NUM_CLASSES = len(CLASS_NAMES)

# Stable mapping between class labels and numeric targets
CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

IDX_TO_CLASS = {
    index: class_name
    for class_name, index in CLASS_TO_IDX.items()
}

# Dataset split names
SPLIT_NAMES = ("train", "val", "test")

# Supported image extensions
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

# Input dimensions expected by the models
IMAGE_SIZE = 224

# ImageNet normalization values for pretrained models
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

# Number of image channels after RGB conversion
IMAGE_CHANNELS = 3


# ============================================================
# 4. TRAINING DEFAULTS
# ============================================================

# These are project defaults, not a claim about final experiment runs.
# Final experiment settings will be explicitly recorded per model.

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 0.0001

OPTIMIZER_NAME = "Adam"
LOSS_FUNCTION_NAME = "CrossEntropyLoss"

# Current pilot training approach:
# Freeze the pretrained backbone and train the classifier head.
FREEZE_BACKBONE = True

# Number of batches to process in parallel.
# Zero is suitable for the current Windows CPU workflow.
NUM_WORKERS = 0


# ============================================================
# 5. REPRODUCIBILITY
# ============================================================

SEED = 42

# Deterministic execution is requested where supported.
DETERMINISTIC = True


# ============================================================
# 6. MODEL CONFIGURATION
# ============================================================

MODEL_NAMES = [
    "resnet50",
    "densenet121",
]

# Pretrained weights are expected for both architectures.
USE_PRETRAINED_WEIGHTS = True


# ============================================================
# 7. EXPERIMENT AND OUTPUT SETTINGS
# ============================================================

# Model-specific output folders
def get_model_output_dir(model_name: str) -> Path:
    """
    Return the experiment output directory for a supported model.

    Example:
        outputs/experiments/resnet50/
    """
    model_name = model_name.lower()

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Supported models: {MODEL_NAMES}"
        )

    return OUTPUT_ROOT / model_name


# ============================================================
# 8. CONFIGURATION VALIDATION
# ============================================================

def validate_config() -> None:
    """
    Validate configuration values without requiring dataset files
    to exist at import time.
    """

    if NUM_CLASSES != 3:
        raise ValueError(
            f"Expected exactly 3 classes, found {NUM_CLASSES}."
        )

    if len(set(CLASS_NAMES)) != len(CLASS_NAMES):
        raise ValueError("Duplicate class names detected.")

    if IMAGE_SIZE <= 0:
        raise ValueError("IMAGE_SIZE must be greater than zero.")

    if BATCH_SIZE <= 0:
        raise ValueError("BATCH_SIZE must be greater than zero.")

    if EPOCHS <= 0:
        raise ValueError("EPOCHS must be greater than zero.")

    if LEARNING_RATE <= 0:
        raise ValueError("LEARNING_RATE must be greater than zero.")

    if NUM_WORKERS < 0:
        raise ValueError("NUM_WORKERS cannot be negative.")

    if len(IMAGE_MEAN) != IMAGE_CHANNELS:
        raise ValueError("IMAGE_MEAN must contain three values.")

    if len(IMAGE_STD) != IMAGE_CHANNELS:
        raise ValueError("IMAGE_STD must contain three values.")

    if any(value <= 0 for value in IMAGE_STD):
        raise ValueError("IMAGE_STD values must be positive.")


def validate_dataset_directories() -> dict:
    """
    Check whether the prepared dataset split directories exist.

    Returns a dictionary containing the existence status of each split.
    This function does not create, modify, or delete dataset files.
    """

    return {
        "train": TRAIN_DIR.is_dir(),
        "val": VAL_DIR.is_dir(),
        "test": TEST_DIR.is_dir(),
    }


# Validate static configuration when this module is imported.
validate_config()
