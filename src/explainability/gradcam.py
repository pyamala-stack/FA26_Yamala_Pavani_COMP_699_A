
"""Generate class-specific Grad-CAM explanations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.models import get_device, load_model
from src.evaluation.evaluate import get_test_transform


IMAGE_SIZE = 224

SUPPORTED_MODELS = (
    "resnet50",
    "densenet121",
)


def get_target_layer(model, model_name):
    model_name = model_name.lower()

    if hasattr(model, "module"):
        model = model.module

    if model_name == "resnet50":
        return model.layer4[-1]

    if model_name == "densenet121":
        return model.features.norm5

    raise ValueError(
        f"Unsupported model: {model_name}"
    )


def load_input_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        original_image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        image_tensor = get_test_transform()(
            image
        ).unsqueeze(0)

    return original_image, image_tensor


def normalize_heatmap(heatmap, epsilon=1e-12):
    heatmap = np.asarray(
        heatmap,
        dtype=np.float32,
    )

    if heatmap.ndim != 2:
        raise ValueError(
            "Heatmap must be two-dimensional."
        )

    if not np.isfinite(heatmap).all():
        raise ValueError(
            "Heatmap contains non-finite values."
        )

    minimum = float(heatmap.min())
    maximum = float(heatmap.max())

    if maximum - minimum <= epsilon:
        return np.zeros_like(
            heatmap,
            dtype=np.float32,
        )

    return (
        (heatmap - minimum)
        / (maximum - minimum)
    ).astype(np.float32)


class GradCAM:

    def __init__(self, model, target_layer, device=None):
        self.model = model

        self.target_layer = target_layer

        if device is None:
            device = next(model.parameters()).device

        self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

        self.activations = None
        self.gradients = None

        self.handle = self.target_layer.register_forward_hook(
            self._capture_activations
        )

    def _capture_activations(self, module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                "Target layer output must be a tensor."
            )

        if output.ndim != 4:
            raise ValueError(
                "Target layer must produce spatial feature maps."
            )

        self.activations = output.detach().clone()

        if not output.requires_grad:
            raise RuntimeError(
                "Target layer output does not support gradients."
            )

        output.register_hook(
            self._capture_gradients
        )

    def _capture_gradients(self, gradients):
        self.gradients = gradients.detach().clone()

    def generate(self, image_tensor, target_class=None):
        if self.handle is None:
            raise RuntimeError(
                "Grad-CAM hooks have been removed."
            )

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        if (
            image_tensor.ndim != 4
            or image_tensor.shape[0] != 1
        ):
            raise ValueError(
                "Grad-CAM requires one image at a time."
            )

        self.activations = None
        self.gradients = None

        self.model.eval()

        self.model.zero_grad(
            set_to_none=True
        )

        with torch.inference_mode(False), torch.enable_grad():
            image_tensor = (
                image_tensor.detach()
                .clone()
                .to(self.device)
                .requires_grad_(True)
            )

            logits = self.model(image_tensor)

            if logits.shape != (1, NUM_CLASSES):
                raise RuntimeError(
                    f"Unexpected output shape: "
                    f"{tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Model output contains non-finite values."
                )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predicted_class = int(
                probabilities.argmax(dim=1).item()
            )

            if target_class is None:
                target_class = predicted_class

            if not isinstance(
                target_class,
                (int, np.integer),
            ):
                raise TypeError(
                    "Target class must be an integer."
                )

            target_class = int(target_class)

            if not 0 <= target_class < NUM_CLASSES:
                raise ValueError(
                    f"Invalid target class: {target_class}"
                )

            target_score = logits[
                0, target_class
            ]

            target_score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Feature maps were not captured."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Gradients were not captured."
            )

        if (
            self.activations.shape
            != self.gradients.shape
        ):
            raise RuntimeError(
                "Activation and gradient shapes differ."
            )

        if not torch.isfinite(self.activations).all():
            raise RuntimeError(
                "Feature maps contain non-finite values."
            )

        if not torch.isfinite(self.gradients).all():
            raise RuntimeError(
                "Gradients contain non-finite values."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        weighted_maps = (
            weights * self.activations
        ).sum(
            dim=1,
            keepdim=True,
        )

        cam = F.relu(weighted_maps)

        raw_cam = (
            cam.squeeze(0)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        raw_min = float(raw_cam.min())
        raw_max = float(raw_cam.max())

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        heatmap = (
            cam.squeeze(0)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        heatmap = normalize_heatmap(
            heatmap
        )

        probability_values = (
            probabilities.detach()
            .cpu()
            .numpy()[0]
        )

        result = {
            "heatmap": heatmap,
            "predicted_class": predicted_class,
            "predicted_class_name":
                CLASS_NAMES[predicted_class],
            "target_class": target_class,
            "target_class_name":
                CLASS_NAMES[target_class],
            "confidence": float(
                probability_values[predicted_class]
            ),
            "target_probability": float(
                probability_values[target_class]
            ),
            "probabilities": [
                float(value)
                for value in probability_values
            ],
            "target_logit": float(
                target_score.detach().cpu().item()
            ),
            "raw_cam_min": raw_min,
            "raw_cam_max": raw_max,
            "is_degenerate": bool(
                raw_max - raw_min <= 1e-12
            ),
            "feature_map_shape": list(
                self.activations.shape[-2:]
            ),
        }

        self.model.zero_grad(
            set_to_none=True
        )

        return result

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

        self.activations = None
        self.gradients = None

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()


def create_heatmap_overlay(
    original_image,
    heatmap,
    alpha=0.40,
    colormap="jet",
):
    if not 0 <= alpha <= 1:
        raise ValueError(
            "Alpha must be between zero and one."
        )

    if isinstance(original_image, Image.Image):
        original_image = np.asarray(
            original_image.convert("RGB"),
            dtype=np.float32,
        ) / 255.0

    else:
        original_image = np.asarray(
            original_image,
            dtype=np.float32,
        )

        if original_image.max() > 1:
            original_image /= 255.0

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32,
    )

    if original_image.ndim != 3:
        raise ValueError(
            "Original image must be an RGB image."
        )

    if original_image.shape[2] != 3:
        raise ValueError(
            "Original image must have three channels."
        )

    if heatmap.shape != original_image.shape[:2]:
        raise ValueError(
            "Image and heatmap dimensions do not match."
        )

    if not np.isfinite(heatmap).all():
        raise ValueError(
            "Heatmap contains non-finite values."
        )

    if np.any(heatmap < 0) or np.any(heatmap > 1):
        raise ValueError(
            "Heatmap values must be between zero and one."
        )

    color_map = plt.get_cmap(colormap)

    colored_heatmap = color_map(
        heatmap
    )[:, :, :3]

    if np.allclose(heatmap, 0):
        overlay = original_image

    else:
        overlay = (
            (1 - alpha) * original_image
            + alpha * colored_heatmap
        )

    overlay = np.clip(
        overlay,
        0,
        1,
    )

    return (
        overlay * 255
    ).astype(np.uint8)


def save_gradcam_visualization(
    original_image,
    result,
    output_path,
    model_name,
    true_class=None,
    alpha=0.40,
):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    heatmap = result["heatmap"]

    overlay = create_heatmap_overlay(
        original_image,
        heatmap,
        alpha=alpha,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    axes[0].imshow(original_image)
    axes[0].set_title("Original X-ray")

    heatmap_plot = axes[1].imshow(
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1,
    )

    axes[1].set_title(
        "Grad-CAM"
        if not result["is_degenerate"]
        else "Grad-CAM (degenerate)"
    )

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for ax in axes:
        ax.axis("off")

    title = (
        f"{model_name.upper()} | "
        f"Prediction: {result['predicted_class_name']} "
        f"({result['confidence']:.2%})\n"
        f"Target: {result['target_class_name']}"
    )

    if true_class is not None:
        title += f" | True class: {true_class}"

    fig.suptitle(
        title,
        fontsize=11,
    )

    fig.colorbar(
        heatmap_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.88]
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def generate_gradcam(
    model_name,
    checkpoint_path,
    image_path,
    target_class=None,
    device=None,
):
    model_name = model_name.lower()

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    if device is None:
        device = get_device()

    model = load_model(
        model_name,
        checkpoint_path,
        device=device,
    )

    original_image, image_tensor = load_input_image(
        image_path
    )

    target_layer = get_target_layer(
        model,
        model_name,
    )

    with GradCAM(
        model,
        target_layer,
        device=device,
    ) as generator:
        result = generator.generate(
            image_tensor,
            target_class=target_class,
        )

    result["model_name"] = model_name

    result["image_path"] = str(
        Path(image_path).resolve()
    )

    result["original_image"] = original_image

    return result
