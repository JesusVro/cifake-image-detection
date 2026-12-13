from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGE_SIZE = 128
NORMALIZE = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def make_transforms(training: bool = False,
                    image_size: int = IMAGE_SIZE,
                    rotation: bool = True):
    ops = [transforms.Resize((image_size, image_size))]
    if training:
        ops.append(transforms.RandomHorizontalFlip())
        if rotation:
            ops.append(transforms.RandomRotation(10))
    ops.extend([transforms.ToTensor(), NORMALIZE])
    return transforms.Compose(ops)


def make_loaders(data_dir: str, batch_size: int, seed: int,
                 workers: int = 2, image_size: int = IMAGE_SIZE,
                 rotation: bool = True):
    root = Path(data_dir)
    train_root, test_root = root / "train", root / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(f"Expected labeled train/ and test/ folders under {root}")

    train_full = datasets.ImageFolder(train_root, transform=make_transforms(training=True, image_size=image_size, rotation=rotation))
    val_full = datasets.ImageFolder(train_root, transform=make_transforms(training=False, image_size=image_size))
    test_set = datasets.ImageFolder(test_root, transform=make_transforms(training=False, image_size=image_size))
    if train_full.class_to_idx != test_set.class_to_idx:
        raise ValueError(f"Train/test class folders differ: {train_full.class_to_idx} vs {test_set.class_to_idx}")
    if len(train_full.classes) != 2:
        raise ValueError(f"Expected two classes, found {train_full.classes}")

    generator = torch.Generator().manual_seed(seed)
    val_size = max(1, round(0.15 * len(train_full)))
    train_size = len(train_full) - val_size
    train_subset, val_subset = torch.utils.data.random_split(train_full, [train_size, val_size], generator=generator)
    # Use identical indices for validation but a transform without augmentation.
    val_subset = Subset(val_full, val_subset.indices)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, test_loader, train_full.classes
