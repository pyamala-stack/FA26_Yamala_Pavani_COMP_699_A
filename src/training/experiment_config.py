
"""Configuration for reproducible ResNet50 and DenseNet121 experiments."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DETERMINISTIC,
    EPOCHS,
    FREEZE_BACKBONE,
    LEARNING_RATE,
    LOSS_FUNCTION_NAME,
    NUM_CLASSES,
    NUM_WORKERS,
    OPTIMIZER_NAME,
    SEED,
    SPLIT_ROOT,
    USE_PRETRAINED_WEIGHTS,
)


@dataclass
class ExperimentConfig:
    """Settings for one controlled model-training experiment."""

    model_name: str
    dataset_root: str = str(SPLIT_ROOT)
    class_names: tuple = tuple(CLASS_NAMES)
    num_classes: int = NUM_CLASSES
    image_size: int = 224
    batch_size: int = BATCH_SIZE
    epochs: int = EPOCHS
    learning_rate: float = LEARNING_RATE
    optimizer_name: str = OPTIMIZER_NAME
    loss_function_name: str = LOSS_FUNCTION_NAME
    pretrained: bool = USE_PRETRAINED_WEIGHTS
    freeze_backbone: bool = FREEZE_BACKBONE
    seed: int = SEED
    deterministic: bool = DETERMINISTIC
    num_workers: int = NUM_WORKERS
    checkpoint_metric: str = "val_accuracy"
    checkpoint_mode: str = "max"

    def __post_init__(self):
        self.model_name = self.model_name.lower().strip()

        if self.model_name not in ("resnet50", "densenet121"):
            raise ValueError(
                "model_name must be 'resnet50' or 'densenet121'."
            )

        if self.num_classes != len(self.class_names):
            raise ValueError(
                "num_classes must match the number of class names."
            )

        if self.num_classes < 2:
            raise ValueError("At least two classes are required.")

        if self.image_size <= 0:
            raise ValueError("image_size must be positive.")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if self.seed < 0:
            raise ValueError("seed must be non-negative.")

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        if self.optimizer_name.lower() != "adam":
            raise ValueError(
                "This training implementation currently supports Adam."
            )

        if self.loss_function_name.lower() != "crossentropyloss":
            raise ValueError(
                "This training implementation currently supports "
                "CrossEntropyLoss."
            )

        if self.checkpoint_metric != "val_accuracy":
            raise ValueError(
                "Checkpoint selection currently uses val_accuracy."
            )

        if self.checkpoint_mode != "max":
            raise ValueError(
                "Validation accuracy must be maximized."
            )

        dataset_path = Path(self.dataset_root)

        if not dataset_path.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_path.resolve()}"
            )

    def to_dict(self):
        """Return a JSON-compatible configuration dictionary."""

        data = asdict(self)
        data["class_names"] = list(self.class_names)
        return data

    def save(self, output_path):
        """Save the experiment configuration as JSON."""

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=4)

        return output_path

    @classmethod
    def from_dict(cls, data):
        """Create a configuration from a dictionary."""

        return cls(**data)
