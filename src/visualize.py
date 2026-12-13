import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from PIL import Image, ImageFilter
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc


VARIANTS = ["clean", "jpeg", "blur"]

LABELS = {
    "clean": "Clean",
    "jpeg": "JPEG compression",
    "blur": "Gaussian blur"
}


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_history(history, output, model_name):
    epochs = [row["epoch"] for row in history]

    # Training and validation loss
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(
        epochs,
        [row["train_loss"] for row in history],
        marker="o",
        label="Training"
    )

    ax.plot(
        epochs,
        [row["val_loss"] for row in history],
        marker="o",
        label="Validation"
    )

    ax.set_title(f"{model_name}: Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output / "training_loss.png")

    # Training and validation F1
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(
        epochs,
        [row["train_f1"] for row in history],
        marker="o",
        label="Training"
    )

    ax.plot(
        epochs,
        [row["val_f1"] for row in history],
        marker="o",
        label="Validation"
    )

    ax.set_title(f"{model_name}: Training and Validation F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 Score")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, output / "training_f1.png")


def plot_confusion_matrices(metrics, output, model_name):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, variant in zip(axes, VARIANTS):
        matrix = np.array(
            metrics[variant][
                "confusion_matrix_rows_true_columns_predicted"
            ]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=metrics[variant]["class_order"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": 10000}
        )

        ax.set_title(LABELS[variant])

    fig.suptitle(f"{model_name}: Confusion Matrices")

    save_figure(fig, output / "confusion_matrices.png")


def plot_roc_curves(rows, output, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))

    for variant in VARIANTS:
        selected = [
            row for row in rows
            if row["corruption"] == variant
        ]

        targets = [
            int(row["true_label"] == "FAKE")
            for row in selected
        ]

        probabilities = [
            float(row["p_fake"])
            for row in selected
        ]

        fpr, tpr, _ = roc_curve(targets, probabilities)
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{LABELS[variant]} (AUC={roc_auc:.4f})"
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    ax.set_title(f"{model_name}: ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")

    save_figure(fig, output / "roc_curves.png")


def plot_performance(metrics, output, model_name):
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(VARIANTS))
    width = 0.25

    measurements = [
        ("accuracy", "Accuracy"),
        ("f1_fake_positive", "F1 Score"),
        ("roc_auc_fake_positive", "ROC-AUC")
    ]

    for index, (key, label) in enumerate(measurements):
        values = [
            metrics[variant][key]
            for variant in VARIANTS
        ]

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=label
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            fontsize=8,
            padding=3
        )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[v] for v in VARIANTS])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_name}: Performance Comparison")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output / "performance_comparison.png")


def plot_predictions(rows, output, model_name):
    clean_rows = [
        row for row in rows
        if row["corruption"] == "clean"
    ]

    groups = [
        ("True Positive", "FAKE", "FAKE"),
        ("True Negative", "REAL", "REAL"),
        ("False Positive", "REAL", "FAKE"),
        ("False Negative", "FAKE", "REAL")
    ]

    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(4, 3, figsize=(9, 10))
    selected_examples = []

    for index, (name, actual, predicted) in enumerate(groups):
        candidates = [
            row for row in clean_rows
            if row["true_label"] == actual
            and row["predicted_label"] == predicted
        ]

        indices = rng.choice(
            len(candidates),
            size=min(3, len(candidates)),
            replace=False
        )

        for ax in axes[index]:
            ax.axis("off")

        for column, choice in enumerate(indices):
            row = candidates[int(choice)]
            selected_examples.append(row)

            with Image.open(row["path"]) as image:
                axes[index, column].imshow(
                    image.convert("RGB"),
                    interpolation="nearest"
                )

            axes[index, column].set_title(
                f"{name}\n"
                f"Actual: {actual} | Pred: {predicted}\n"
                f"P(FAKE): {float(row['p_fake']):.3f}",
                fontsize=9
            )

    fig.suptitle(f"{model_name}: Representative Predictions")

    save_figure(fig, output / "representative_predictions.png")

    # Save the selected examples for reproducibility.
    if selected_examples:
        with (output / "selected_examples.csv").open(
            "w", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, lineterminator="\n",
                fieldnames=list(selected_examples[0].keys())
            )
            writer.writeheader()
            writer.writerows(selected_examples)


def plot_corruption_examples(rows, settings, output, model_name):
    # Select one real and one fake image that were correctly
    # classified when clean.
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))

    lookup = {
        (row["path"], row["corruption"]): row
        for row in rows
    }

    for index, label in enumerate(["FAKE", "REAL"]):
        candidates = [
            row for row in rows
            if row["corruption"] == "clean"
            and row["true_label"] == label
            and row["predicted_label"] == label
        ]

        for ax in axes[index]:
            ax.axis("off")

        if not candidates:
            continue

        row = candidates[int(rng.integers(len(candidates)))]

        with Image.open(row["path"]) as source:
            image = source.convert("RGB")

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=settings["jpeg_quality"]
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            jpeg = compressed.convert("RGB")

        blur = image.filter(
            ImageFilter.GaussianBlur(
                radius=settings["blur_radius"]
            )
        )

        for column, (variant, modified) in enumerate(
            zip(VARIANTS, [image, jpeg, blur])
        ):
            prediction = lookup[(row["path"], variant)]

            axes[index, column].imshow(
                modified,
                interpolation="nearest"
            )

            axes[index, column].set_title(
                f"{LABELS[variant]}\n"
                f"Actual: {label}\n"
                f"Pred: {prediction['predicted_label']}\n"
                f"P(FAKE): {float(prediction['p_fake']):.3f}",
                fontsize=10
            )

    fig.suptitle(f"{model_name}: Effects of Image Modifications")

    save_figure(fig, output / "corruption_examples.png")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--results", required=True)
    parser.add_argument("--model-name", default="Custom CNN")

    args = parser.parse_args()

    root = Path(args.results)
    evaluation = root / "evaluation"
    output = root / "figures"

    output.mkdir(parents=True, exist_ok=True)

    history = json.loads(
        (root / "history.json").read_text()
    )

    metrics = {
        variant: json.loads(
            (evaluation / f"{variant}_metrics.json").read_text()
        )
        for variant in VARIANTS
    }

    settings = json.loads(
        (evaluation / "evaluation_settings.json").read_text()
    )

    with (evaluation / "predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))

    plot_history(history, output, args.model_name)
    plot_confusion_matrices(metrics, output, args.model_name)
    plot_roc_curves(rows, output, args.model_name)
    plot_performance(metrics, output, args.model_name)
    plot_predictions(rows, output, args.model_name)

    plot_corruption_examples(
        rows, settings, output, args.model_name
    )

    print("\nAll visualizations generated successfully.")


if __name__ == "__main__":
    main()
