import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import (confusion_matrix, f1_score, roc_auc_score,
                             precision_score, recall_score, accuracy_score)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.data import IMAGE_SIZE, NORMALIZE
from src.models import build_model


class CorruptedImageFolder(datasets.ImageFolder):
    def __init__(self, root, corruption="clean", jpeg_quality=35, blur_radius=1.5, noise_std=18):
        super().__init__(root, transform=None)
        self.corruption = corruption
        self.jpeg_quality = jpeg_quality
        self.blur_radius = blur_radius
        self.noise_std = noise_std
        self.tensor_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), NORMALIZE
        ])

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.loader(path).convert("RGB")
        if self.corruption == "jpeg":
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=self.jpeg_quality)
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        elif self.corruption == "blur":
            image = image.filter(ImageFilter.GaussianBlur(radius=self.blur_radius))
        elif self.corruption == "noise":
            array = np.asarray(image, dtype=np.float32)
            rng = np.random.default_rng(seed=index)
            array = np.clip(array + rng.normal(0, self.noise_std, array.shape), 0, 255).astype(np.uint8)
            image = Image.fromarray(array)
        return self.tensor_transform(image), target, path


def evaluate_variant(model, loader, device, class_names, fake_label):
    model.eval()
    y_true, y_pred, y_fake_prob, rows = [], [], [], []
    with torch.no_grad():
        for images, targets, paths in tqdm(loader, desc="Evaluating", leave=False):
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1).cpu().numpy()
            predictions = probabilities.argmax(axis=1)
            for path, target, prediction, probs in zip(paths, targets.tolist(), predictions.tolist(), probabilities):
                y_true.append(target)
                y_pred.append(prediction)
                y_fake_prob.append(float(probs[fake_label]))
                rows.append({"image": str(Path(path).name), "path": path,
                             "true_label": class_names[target], "predicted_label": class_names[prediction],
                             "p_fake": float(probs[fake_label]), "correct": target == prediction})

    auc = roc_auc_score(np.asarray(y_true) == fake_label, y_fake_prob)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_fake_positive": float(f1_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "precision_fake_positive": float(precision_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "recall_fake_positive": float(recall_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "roc_auc_fake_positive": float(auc),
        "class_order": class_names,
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(y_true, y_pred, labels=range(len(class_names))).tolist(),
        "n_images": len(y_true),
    }
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Dataset root containing test/FAKE and test/REAL")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--jpeg-quality", type=int, default=35)
    parser.add_argument("--blur-radius", type=float, default=1.5)
    parser.add_argument("--noise-std", type=float, default=18)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names = checkpoint["classes"]
    if "FAKE" not in class_names:
        raise ValueError(f"Expected a FAKE class; checkpoint has {class_names}")
    fake_label = class_names.index("FAKE")
    model = build_model(checkpoint["model_name"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["model"])

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    settings = {"jpeg_quality": args.jpeg_quality, "blur_radius": args.blur_radius,
                "noise_std_pixel_levels": args.noise_std, "image_size": IMAGE_SIZE}
    for variant in ["clean", "jpeg", "blur", "noise"]:
        dataset = CorruptedImageFolder(Path(args.data) / "test", variant,
                                       args.jpeg_quality, args.blur_radius, args.noise_std)
        if dataset.class_to_idx != {name: i for i, name in enumerate(class_names)}:
            raise ValueError(f"Dataset classes {dataset.class_to_idx} differ from checkpoint classes {class_names}")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        metrics, rows = evaluate_variant(model, loader, device, class_names, fake_label)
        metrics["corruption"] = variant
        metrics["corruption_settings"] = settings
        (out / f"{variant}_metrics.json").write_text(json.dumps(metrics, indent=2))
        for row in rows:
            row["corruption"] = variant
        all_rows.extend(rows)
        print(json.dumps({"corruption": variant, **{k: metrics[k] for k in
                         ["accuracy", "f1_fake_positive", "roc_auc_fake_positive"]}}))

    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["corruption", "image", "path", "true_label",
                                                   "predicted_label", "p_fake", "correct"])
        writer.writeheader()
        writer.writerows(all_rows)

    # Save examples from clean test predictions for the report.
    clean_rows = [row for row in all_rows if row["corruption"] == "clean"]
    correct = [row for row in clean_rows if row["correct"]][:10]
    incorrect = [row for row in clean_rows if not row["correct"]][:10]
    with (out / "representative_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["corruption", "image", "path", "true_label",
                                                   "predicted_label", "p_fake", "correct"])
        writer.writeheader()
        writer.writerows(correct + incorrect)
    (out / "evaluation_settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
