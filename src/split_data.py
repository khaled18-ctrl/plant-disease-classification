from pathlib import Path
import hashlib
import json
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    raw_dir = Path(cfg["paths"]["raw_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])

    splits_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted([d.name for d in raw_dir.iterdir() if d.is_dir()])
    if not classes:
        raise FileNotFoundError(f"مفيش مجلدات فئات جوه {raw_dir}. حط صور PlantVillage الأول.")

    label_to_idx = {cls: i for i, cls in enumerate(classes)}
    rows = []
    for cls in classes:
        for p in sorted((raw_dir / cls).rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTS:
                h = hashlib.md5(p.read_bytes()).hexdigest()
                rows.append({"path": str(p), "label": cls, "target": label_to_idx[cls], "md5": h})

    df = pd.DataFrame(rows)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)
    dropped = before_dedup - len(df)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["target"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["target"], random_state=seed
    )

    train_df.drop(columns=["md5"]).to_csv(splits_dir / "train.csv", index=False)
    val_df.drop(columns=["md5"]).to_csv(splits_dir / "val.csv", index=False)
    test_df.drop(columns=["md5"]).to_csv(splits_dir / "test.csv", index=False)

    with open(cfg["paths"]["label_map"], "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, ensure_ascii=False, indent=2)

    print(
        f"Classes: {len(classes)} | Total: {before_dedup} | Deduped: {len(df)} (dropped {dropped}) | "
        f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}"
    )


if __name__ == "__main__":
    main()
