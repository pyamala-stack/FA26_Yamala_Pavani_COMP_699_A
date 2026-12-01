
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGE_MEAN,
    IMAGE_STD,
    IMAGE_EXTENSIONS,
    SPLIT_ROOT,
    SPLIT_NAMES,
)


class ChestXrayDataset(Dataset):
    def __init__(self, root=None, split="train", train=False):
        self.root = Path(root) if root is not None else SPLIT_ROOT
        self.split = split
        self.train = train

        if self.split not in SPLIT_NAMES:
            raise ValueError(
                f"Invalid split '{self.split}'. "
                f"Expected one of: {SPLIT_NAMES}"
            )

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset root does not exist: {self.root.resolve()}"
            )

        self.split_dir = self.root / self.split

        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split directory not found: "
                f"{self.split_dir.resolve()}"
            )

        self.classes = CLASS_NAMES.copy()
        self.class_to_idx = CLASS_TO_IDX.copy()
        self.samples = []

        for class_name in self.classes:
            class_folder = self.split_dir / class_name

            if not class_folder.is_dir():
                raise FileNotFoundError(
                    f"Required class folder is missing: "
                    f"{class_folder.resolve()}"
                )

            image_paths = sorted(
                path
                for path in class_folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

            if not image_paths:
                raise RuntimeError(
                    f"No supported images found in: "
                    f"{class_folder.resolve()}"
                )

            label = self.class_to_idx[class_name]

            self.samples.extend(
                (path, label)
                for path in image_paths
            )

        operations = [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        ]

        if self.train:
            operations.append(
                transforms.RandomHorizontalFlip(p=0.5)
            )

        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGE_MEAN,
                std=IMAGE_STD,
            ),
        ])

        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image.load()

        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(
                f"Unable to read image: {image_path}"
            ) from error

        image_tensor = self.transform(image)

        return image_tensor, label, str(image_path)

    def get_class_counts(self):
        counts = {
            class_name: 0
            for class_name in self.classes
        }

        for _, label in self.samples:
            class_name = self.classes[label]
            counts[class_name] += 1

        return counts
