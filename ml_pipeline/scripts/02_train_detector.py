"""
02_train_detector.py
Huấn luyện Stage 1: Fruit Object Detector (YOLO11n / YOLO26n) trên 4 lớp:
  0: apple, 1: banana, 2: orange, 3: tomato
"""

import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "fruit_project.yaml")
    parser.add_argument("--data-yaml", type=Path, required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "detector")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["training"]["detector"]

    model = YOLO(cfg["base_model"])
    model.train(
        data=str(args.data_yaml),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        project=str(args.out_dir),
        name="fruit_det",
        exist_ok=True,
        hsv_h=0.01,   # Keep hue shift minimal so ripeness color cues stay realistic
        hsv_s=0.4,
        hsv_v=0.3,
        mosaic=0.8,
        patience=10,
        device=0,
    )
    print(f"[DONE] Best weights saved at: {args.out_dir / 'fruit_det' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
