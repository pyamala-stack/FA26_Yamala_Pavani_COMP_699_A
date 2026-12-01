
"""ResNet50 and DenseNet121 architectures for three-class classification."""

from torchvision import models
from torch import nn

from src.config import (
    NUM_CLASSES,
    USE_PRETRAINED_WEIGHTS,
    FREEZE_BACKBONE,
)


SUPPORTED_MODELS = ("resnet50", "densenet121")


def get_supported_models():
    """Return the supported model names."""
    return list(SUPPORTED_MODELS)


def _validate_model_name(model_name):
    """Validate a model name."""

    if not isinstance(model_name, str):
        raise TypeError("Model name must be a string.")

    model_name = model_name.lower().strip()

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Choose from {SUPPORTED_MODELS}."
        )

    return model_name


def _configure_trainable_parameters(model, freeze_backbone):
    """Configure backbone and classifier trainability."""

    if not isinstance(freeze_backbone, bool):
        raise TypeError("freeze_backbone must be a boolean.")

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

        classifier = (
            model.fc
            if hasattr(model, "fc")
            else model.classifier
        )

        for parameter in classifier.parameters():
            parameter.requires_grad = True

    else:
        for parameter in model.parameters():
            parameter.requires_grad = True

    return model


def build_resnet50(
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_WEIGHTS,
    freeze_backbone=FREEZE_BACKBONE,
):
    """Build ResNet50 with a custom classification layer."""

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2.")

    if not isinstance(pretrained, bool):
        raise TypeError("pretrained must be a boolean.")

    weights = (
        models.ResNet50_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.resnet50(weights=weights)

    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes,
    )

    model = _configure_trainable_parameters(
        model,
        freeze_backbone,
    )

    return model


def build_densenet121(
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_WEIGHTS,
    freeze_backbone=FREEZE_BACKBONE,
):
    """Build DenseNet121 with a custom classification layer."""

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least 2.")

    if not isinstance(pretrained, bool):
        raise TypeError("pretrained must be a boolean.")

    weights = (
        models.DenseNet121_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.densenet121(weights=weights)

    input_features = model.classifier.in_features

    model.classifier = nn.Linear(
        input_features,
        num_classes,
    )

    model = _configure_trainable_parameters(
        model,
        freeze_backbone,
    )

    return model


def build_model(
    model_name,
    num_classes=NUM_CLASSES,
    pretrained=USE_PRETRAINED_WEIGHTS,
    freeze_backbone=FREEZE_BACKBONE,
):
    """Build the requested classification architecture."""

    model_name = _validate_model_name(model_name)

    if model_name == "resnet50":
        return build_resnet50(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    return build_densenet121(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
