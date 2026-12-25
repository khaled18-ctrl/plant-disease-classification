import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from src.dataset import build_dataloaders
from src.models import build_model


@torch.no_grad()
def predict_test(model, loader, device):
    model.eval()
    preds = []
    targets = []
    for images, labels in tqdm(loader, desc="Evaluate", leave=False):
        images = images.to(device)
        outputs = model(images)
        preds.extend(outputs.argmax(dim=1).cpu().numpy())
        targets.extend(labels.numpy())
    return np.array(targets), np.array(preds)


def plot_confusion_matrix(cm, class_names, save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["ann", "cnn", "resnet18"])
    args = parser.parse_args()

    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = build_dataloaders(
        splits_dir=cfg["paths"]["splits_dir"],
        image_size=cfg["image_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )

    with open(cfg["paths"]["label_map"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    idx_to_label = {int(v): k for k, v in label_map.items()}
    class_names = [idx_to_label[i] for i in range(len(idx_to_label))]

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    plots_dir = Path(cfg["paths"]["plots_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary = []

    for model_name in args.models:
        ckpt_path = ckpt_dir / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            print(f"Skipping {model_name}: checkpoint not found at {ckpt_path}")
            continue

        ckpt = torch.load(ckpt_path, map_location=device)
        model = build_model(
            model_name=model_name,
            image_size=ckpt.get("image_size", cfg["image_size"]),
            num_classes=ckpt.get("num_classes", cfg["num_classes"]),
            freeze_backbone=False,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        y_true, y_pred = predict_test(model, test_loader, device)

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

        report = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        with open(metrics_dir / f"{model_name}_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        cm = confusion_matrix(y_true, y_pred)
        plot_confusion_matrix(
            cm,
            class_names,
            plots_dir / f"{model_name}_confusion_matrix.png",
            title=f"{model_name.upper()} - Confusion Matrix",
        )

        summary.append({
            "model": model_name,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
        })

    if summary:
        summary_df = pd.DataFrame(summary).sort_values(by="macro_f1", ascending=False)
        summary_df.to_csv(metrics_dir / "comparison_summary.csv", index=False)
        with open(metrics_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
