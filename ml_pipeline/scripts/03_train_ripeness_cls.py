"""
03_train_ripeness_cls.py
Huấn luyện Stage 2: MobileNetV3-Large Ripeness Classifier (16 lớp fruit_ripeness).
Giữ Hue jitter cực nhỏ (±0.02) vì màu sắc là đặc trưng quyết định độ chín.
"""

import argparse
from pathlib import Path
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "fruit_project.yaml")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to data_ripeness (train/val/test)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "classifier")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)
    cls_cfg = full_cfg["training"]["classifier"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(cls_cfg["imgsz"], scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((cls_cfg["imgsz"], cls_cfg["imgsz"])),
        transforms.ToTensor(),
    ])

    train_ds = datasets.ImageFolder(args.data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data_dir / "val", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=cls_cfg["batch"], shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cls_cfg["batch"], shuffle=False, num_workers=2, pin_memory=True)

    # Save exact class index order for Android labels.txt
    (args.out_dir / "ripeness_labels.txt").write_text("\n".join(train_ds.classes), encoding="utf-8")

    model = build_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cls_cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cls_cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cls_cfg["epochs"])

    best_acc = 0.0
    for epoch in range(1, cls_cfg["epochs"] + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{cls_cfg['epochs']} | val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out_dir / "ripeness_best.pt")

    print(f"[DONE] Best val_acc={best_acc:.4f} saved at {args.out_dir / 'ripeness_best.pt'}")


if __name__ == "__main__":
    main()
