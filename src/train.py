import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.dataset import build_dataloaders
from src.models import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def set_frozen_batchnorm_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    set_frozen_batchnorm_eval(model)
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in tqdm(loader, desc="Val", leave=False):
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

    total = len(all_targets)
    acc = float((np.array(all_preds) == np.array(all_targets)).mean())
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return running_loss / total, acc, macro_f1


def main():
    label_map_path = cfg["paths"]["label_map"]
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_map = json.load(f)
        num_classes = len(label_map)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["ann", "cnn", "resnet18"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--unfreeze-resnet", action="store_true")
    args = parser.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model: {args.model}")

    epochs = args.epochs or cfg["training"]["epochs"]
    lr = args.lr or cfg["training"]["lr"]
    weight_decay = cfg["training"]["weight_decay"]
    patience = cfg["training"]["patience"]

    train_loader, val_loader, _ = build_dataloaders(
        splits_dir=cfg["paths"]["splits_dir"],
        image_size=cfg["image_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )

    freeze_backbone = not args.unfreeze_resnet
    model = build_model(
        model_name=args.model,
        image_size=cfg["image_size"],
        num_classes=num_classes,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    epochs_no_improve = 0
    history = []
    ckpt_path = ckpt_dir / f"{args.model}_best.pt"

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
        }
        history.append(row)

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "image_size": cfg["image_size"],
                    "num_classes": num_classes,
                    "val_macro_f1": val_f1,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    history_path = metrics_dir / f"{args.model}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"Best val_macro_f1: {best_f1:.4f} | Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
