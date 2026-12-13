import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from tqdm import tqdm

from src.data import make_loaders
from src.models import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, positive_label, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, count, targets_all, preds_all = 0.0, 0, [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in tqdm(loader, leave=False):
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            batch_n = targets.size(0)
            loss_sum += loss.item() * batch_n
            count += batch_n
            targets_all.extend(targets.cpu().tolist())
            preds_all.extend(logits.argmax(1).cpu().tolist())
    return loss_sum / count, f1_score(targets_all, preds_all, average="binary",
                                      pos_label=positive_label, zero_division=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _, classes = make_loaders(args.data, args.batch_size, args.seed, args.workers)
    if "FAKE" not in classes:
        raise ValueError(f"Expected a FAKE class folder; found {classes}")
    fake_label = classes.index("FAKE")
    model = build_model(args.model, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = run_epoch(model, train_loader, loss_fn, device, fake_label, optimizer)
        val_loss, val_f1 = run_epoch(model, val_loader, loss_fn, device, fake_label)
        record = {"epoch": epoch, "train_loss": train_loss, "train_f1": train_f1,
                  "val_loss": val_loss, "val_f1": val_f1}
        history.append(record)
        print(json.dumps(record))
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model": model.state_dict(), "model_name": args.model,
                        "classes": classes, "image_size": 128, "seed": args.seed,
                        "args": vars(args)}, out / "best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation F1: {best_f1:.4f}; checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
