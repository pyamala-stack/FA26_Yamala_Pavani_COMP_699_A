
"""Model device management and checkpoint utilities."""

from pathlib import Path

import torch

from src.config import (
    CLASS_NAMES,
    NUM_CLASSES,
    MODEL_NAMES,
)

from src.models.architectures import build_model


def get_device():
    """Return the best available computation device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def save_model_checkpoint(
    model,
    checkpoint_path,
    model_name,
    epoch=None,
    optimizer=None,
    best_val_accuracy=None,
):
    """Save model weights and experiment metadata."""

    model_name = model_name.lower().strip()

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model name: {model_name}. "
            f"Expected one of {MODEL_NAMES}."
        )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_name": model_name,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES.copy(),
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_val_accuracy": best_val_accuracy,
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


def _read_checkpoint(checkpoint_path, device):
    """Read a checkpoint using safe weight loading when supported."""

    try:
        return torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        return torch.load(
            checkpoint_path,
            map_location=device,
        )


def _extract_state_dict(checkpoint):
    """Extract model weights from supported checkpoint formats."""

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary.")

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain valid model weights.")

    if all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    return state_dict


def load_model_checkpoint(
    model,
    checkpoint_path,
    device=None,
    strict=True,
):
    """Load saved weights into an existing model."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}"
        )

    if device is None:
        device = get_device()

    checkpoint = _read_checkpoint(
        checkpoint_path,
        device,
    )

    state_dict = _extract_state_dict(checkpoint)

    model.load_state_dict(
        state_dict,
        strict=strict,
    )

    model = model.to(device)

    return checkpoint


def load_model(
    model_name,
    checkpoint_path,
    device=None,
    freeze_backbone=False,
):
    """Build a model and load its saved checkpoint."""

    model_name = model_name.lower().strip()

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model name: {model_name}. "
            f"Expected one of {MODEL_NAMES}."
        )

    if device is None:
        device = get_device()

    model = build_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=freeze_backbone,
    )

    checkpoint = load_model_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    saved_model_name = checkpoint.get("model_name")

    if saved_model_name is not None and saved_model_name != model_name:
        raise ValueError(
            f"Checkpoint belongs to {saved_model_name}, "
            f"not {model_name}."
        )

    saved_classes = checkpoint.get("class_names")

    if saved_classes is not None and saved_classes != CLASS_NAMES:
        raise ValueError(
            "Checkpoint class order does not match the project configuration."
        )

    model.eval()

    return model
