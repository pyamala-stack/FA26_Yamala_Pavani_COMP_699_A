
"""Training package for controlled chest X-ray experiments."""

from src.training.experiment_config import ExperimentConfig

__version__ = "1.0.0"

__all__ = [
    "ExperimentConfig",
    "train_model",
    "run_experiments",
]


def __getattr__(name):
    if name in {"train_model", "run_experiments"}:
        from src.training import trainer

        return getattr(trainer, name)

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )
