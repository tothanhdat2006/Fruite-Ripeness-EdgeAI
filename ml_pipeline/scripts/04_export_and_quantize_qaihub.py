"""
04_export_and_quantize_qaihub.py
Export Stage 1 (YOLO split-head: boxes + scores) & Stage 2 (MobileNetV3) sang ONNX,
sau đó lượng tử hóa INT8 (W8A8, range_scheme=min_max) và biên dịch sang .tflite qua Qualcomm AI Hub.
"""

import argparse
import os
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml
from ultralytics import YOLO


class SplitHeadYoloWrapper(nn.Module):
    """Wrap Ultralytics YOLO so boxes [1,4,N] and scores [1,C,N] are separate output tensors.
    Prevents Concatenated Head Collapse during INT8 per-tensor quantization (Lesson 5 finding).
    """
    def __init__(self, yolo_model: nn.Module):
        super().__init__()
        self.model = yolo_model

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        boxes = out[:, :4, :]
        scores = out[:, 4:, :]
        return boxes, scores


def export_detector_onnx(weights_pt: Path, onnx_path: Path, imgsz: int = 640) -> None:
    yolo = YOLO(str(weights_pt))
    nn_model = yolo.model.eval().cpu()
    wrapper = SplitHeadYoloWrapper(nn_model).eval()
    dummy = torch.randn(1, 3, imgsz, imgsz)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["images"],
        output_names=["boxes", "scores"],
        dynamic_axes=None,
    )
    print(f"[INFO] Exported split-head detector ONNX -> {onnx_path}")


def export_classifier_onnx(weights_pt: Path, num_classes: int, onnx_path: Path, imgsz: int = 224) -> None:
    from torchvision import models
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    model.load_state_dict(torch.load(weights_pt, map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 3, imgsz, imgsz)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes=None,
    )
    print(f"[INFO] Exported classifier ONNX -> {onnx_path}")


def quantize_and_compile_qaihub(
    onnx_path: Path,
    cal_h5_path: Path,
    input_name: str,
    input_shape: tuple,
    device_name: str,
    out_tflite_path: Path,
    range_scheme: str = "min_max",
) -> None:
    import qai_hub as hub

    token = os.environ.get("QAI_HUB_API_TOKEN")
    if token:
        os.system(f"qai-hub configure --api_token {token} > /dev/null 2>&1 || qai-hub configure --api_token {token} > NUL 2>&1")

    with h5py.File(cal_h5_path, "r") as f:
        cal_arr = f["data"][:].astype(np.float32)

    uploaded_model = hub.upload_model(str(onnx_path))
    cal_data = {input_name: [cal_arr[i : i + 1] for i in range(len(cal_arr))]}

    quant_job = hub.submit_quantize_job(
        model=uploaded_model,
        calibration_data=cal_data,
        weights_dtype=hub.QuantizeDtype.INT8,
        activations_dtype=hub.QuantizeDtype.INT8,
        options=f"--range_scheme {range_scheme}",
    )
    quant_model = quant_job.get_target_model()

    compile_job = hub.submit_compile_job(
        model=quant_model,
        device=hub.Device(device_name),
        input_specs={input_name: input_shape},
        options="--target_runtime tflite --quantize_io",
    )
    compiled_model = compile_job.get_target_model()
    compiled_model.download(str(out_tflite_path))
    print(f"[DONE] Downloaded W8A8 TFLite -> {out_tflite_path}")

    profile_job = hub.submit_profile_job(
        model=compiled_model,
        device=hub.Device(device_name),
    )
    print(f"[INFO] QAI-Hub Profile Job submitted: {profile_job.job_id} ({profile_job.url})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "fruit_project.yaml")
    parser.add_argument("--det-pt", type=Path, required=True)
    parser.add_argument("--cls-pt", type=Path, required=True)
    parser.add_argument("--cal-det", type=Path, required=True)
    parser.add_argument("--cal-cls", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    num_cls = len(cfg["taxonomy"]["joint_classes"])
    qcfg = cfg["quantization"]

    det_onnx = args.out_dir / "fruit_detector_split.onnx"
    cls_onnx = args.out_dir / "ripeness_cls.onnx"
    export_detector_onnx(args.det_pt, det_onnx, imgsz=640)
    export_classifier_onnx(args.cls_pt, num_cls, cls_onnx, imgsz=224)

    quantize_and_compile_qaihub(
        det_onnx,
        args.cal_det,
        "images",
        (1, 3, 640, 640),
        qcfg["target_device"],
        args.out_dir / "fruit_detector_w8a8.tflite",
        range_scheme=qcfg["range_scheme"],
    )
    quantize_and_compile_qaihub(
        cls_onnx,
        args.cal_cls,
        "image",
        (1, 3, 224, 224),
        qcfg["target_device"],
        args.out_dir / "ripeness_cls_w8a8.tflite",
        range_scheme=qcfg["range_scheme"],
    )


if __name__ == "__main__":
    main()
