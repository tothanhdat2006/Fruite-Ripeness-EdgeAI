"""
01_prepare_datasets.py
Tải, chuẩn hóa nhãn và tạo tập dữ liệu sạch (không rò rỉ) cho:
  - Stage 1: Fruit Object Detection (YOLO format, 4 classes: apple, banana, orange, tomato)
  - Stage 2: Fruit Ripeness Classification (ImageFolder, 16 joint classes: fruit_ripeness)
Hỗ trợ chạy cả cục bộ lẫn trên Kaggle Notebook (sử dụng KAGGLE_USERNAME/KAGGLE_KEY).
"""

import argparse
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import yaml
from PIL import Image


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_pair(raw_label: str, cfg: dict) -> Tuple[str, str] | None:
    """Map raw label string from HF/Kaggle into canonical (fruit, ripeness)."""
    text = raw_label.lower().replace("-", "_").replace(" ", "_").strip()
    fruit_aliases: Dict[str, str] = cfg["label_mapping"]["fruit_aliases"]
    ripeness_aliases: Dict[str, str] = cfg["label_mapping"]["ripeness_aliases"]

    detected_fruit = None
    for alias, canon in fruit_aliases.items():
        if alias in text:
            detected_fruit = canon
            break

    detected_ripeness = None
    # Check longer aliases first (e.g., overripe before ripe, unripe before ripe)
    for alias in sorted(ripeness_aliases.keys(), key=len, reverse=True):
        if alias in text:
            detected_ripeness = ripeness_aliases[alias]
            break

    if detected_fruit and detected_ripeness:
        return detected_fruit, detected_ripeness
    return None


def prepare_huggingface_classification(cfg: dict, out_dir: Path, max_per_class: int = 800) -> Dict[str, int]:
    """Stream/download HF classification datasets and save normalized crops."""
    from datasets import load_dataset

    counts: Dict[str, int] = {cls: 0 for cls in cfg["taxonomy"]["joint_classes"]}
    sources = [
        ("Genius-Society/fruit_quality", "train"),
        ("darthraider/fruit-ripeness-detection-dataset", "train"),
        ("Densu341/Fresh-rotten-fruit", "train"),
    ]

    raw_pool_dir = out_dir / "_raw_cls_pool"
    raw_pool_dir.mkdir(parents=True, exist_ok=True)
    for cls in counts:
        (raw_pool_dir / cls).mkdir(exist_ok=True)

    for repo_id, split in sources:
        try:
            ds = load_dataset(repo_id, split=split, streaming=True)
            label_feat = ds.features.get("label")
            for idx, row in enumerate(ds):
                img = row.get("image")
                raw_lbl = row.get("label")
                if img is None or raw_lbl is None:
                    continue
                if hasattr(label_feat, "int2str") and isinstance(raw_lbl, int):
                    lbl_str = label_feat.int2str(raw_lbl)
                else:
                    lbl_str = str(raw_lbl)

                pair = normalize_pair(lbl_str, cfg)
                if not pair:
                    continue
                joint_cls = f"{pair[0]}_{pair[1]}"
                if counts[joint_cls] >= max_per_class:
                    continue

                save_path = raw_pool_dir / joint_cls / f"{repo_id.replace('/', '_')}_{idx}.jpg"
                img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR).save(save_path, quality=92)
                counts[joint_cls] += 1

                if all(v >= max_per_class for v in counts.values()):
                    break
        except Exception as exc:
            print(f"[WARN] Skipping {repo_id}: {exc}")

    return counts


def split_classification_dataset(raw_pool_dir: Path, out_cls_dir: Path, seed: int = 42) -> None:
    """Stratified 80/10/10 split without data leakage."""
    rng = random.Random(seed)
    for split in ("train", "val", "test"):
        (out_cls_dir / split).mkdir(parents=True, exist_ok=True)

    for cls_dir in sorted(raw_pool_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        files = sorted(cls_dir.glob("*.jpg"))
        if not files:
            continue
        rng.shuffle(files)
        n = len(files)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        splits = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        for split_name, items in splits.items():
            target = out_cls_dir / split_name / cls_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for src in items:
                shutil.copy2(src, target / src.name)


def build_calibration_h5(image_paths: List[Path], out_h5: Path, size: int, nchw: bool) -> None:
    """Create calibration HDF5 dataset for Qualcomm AI Hub INT8 quantization."""
    arrs = []
    for p in image_paths:
        img = Image.open(p).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if nchw:
            arr = np.transpose(arr, (2, 0, 1))
        arrs.append(arr)
    if not arrs:
        raise RuntimeError(f"No images found to build calibration set {out_h5}")
    batch = np.stack(arrs, axis=0)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("data", data=batch)
    print(f"[INFO] Saved calibration dataset {out_h5}: shape={batch.shape}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "fruit_project.yaml")
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parents[1] / "workspace")
    parser.add_argument("--max-per-class", type=int, default=600)
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    print("[STEP 1] Preparing Hugging Face classification data...")
    counts = prepare_huggingface_classification(cfg, args.work_dir, max_per_class=args.max_per_class)
    print("[INFO] Collected class counts:", counts)

    cls_out = args.work_dir / "data_ripeness"
    split_classification_dataset(args.work_dir / "_raw_cls_pool", cls_out, seed=cfg["project"]["seed"])

    val_imgs = list((cls_out / "val").rglob("*.jpg"))
    random.Random(cfg["project"]["seed"]).shuffle(val_imgs)
    cal_n = min(cfg["training"]["classifier"]["calibration_samples"], len(val_imgs))
    if cal_n > 0:
        build_calibration_h5(val_imgs[:cal_n], args.work_dir / "calibration_cls.h5", size=224, nchw=True)

    print("[DONE] Dataset preparation complete.")


if __name__ == "__main__":
    main()
