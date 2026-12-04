"""
05_evaluate_fidelity.py
Kiểm tra độ bảo toàn (FP32 ONNX vs INT8 W8A8 TFLite) và đo Accuracy / Macro-F1 Stage 2.
"""

import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import classification_report, f1_score


def inspect_tflite_io(tflite_path: Path) -> None:
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=str(tflite_path))
    except ImportError:
        import ai_edge_litert.interpreter as litert
        interp = litert.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    print(f"\n=== TFLite Inspect: {tflite_path.name} ===")
    for t in interp.get_input_details():
        print("  IN :", t["name"], t["shape"], t["dtype"], t["quantization"])
    for t in interp.get_output_details():
        print("  OUT:", t["name"], t["shape"], t["dtype"], t["quantization"])


def evaluate_classifier_fidelity(onnx_path: Path, tflite_path: Path, test_dir: Path, labels: list[str]) -> None:
    import tensorflow as tf

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    y_true, y_fp32, y_int8 = [], [], []
    for cls_idx, cls_name in enumerate(labels):
        cls_folder = test_dir / cls_name
        if not cls_folder.exists():
            continue
        for img_path in sorted(cls_folder.glob("*.jpg"))[:30]:
            img = Image.open(img_path).convert("RGB").resize((224, 224))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            nchw = np.transpose(arr, (2, 0, 1))[None, ...]
            fp32_logits = sess.run(None, {in_name: nchw})[0][0]

            # Prepare TFLite input according to shape/dtype
            if tuple(in_det["shape"]) == (1, 224, 224, 3):
                tfl_in = arr[None, ...]
            else:
                tfl_in = nchw
            if in_det["dtype"] == np.uint8:
                scale, zp = in_det["quantization"]
                tfl_in = np.clip(np.round(tfl_in / scale) + zp, 0, 255).astype(np.uint8)
            interp.set_tensor(in_det["index"], tfl_in)
            interp.invoke()
            raw_out = interp.get_tensor(out_det["index"])[0]
            if out_det["dtype"] == np.uint8:
                so, zo = out_det["quantization"]
                int8_logits = so * (raw_out.astype(np.float32) - zo)
            else:
                int8_logits = raw_out

            y_true.append(cls_idx)
            y_fp32.append(int(np.argmax(fp32_logits)))
            y_int8.append(int(np.argmax(int8_logits)))

    if not y_true:
        print("[WARN] No test images evaluated.")
        return
    print(f"FP32 Macro-F1: {f1_score(y_true, y_fp32, average='macro'):.4f}")
    print(f"W8A8 Macro-F1: {f1_score(y_true, y_int8, average='macro'):.4f}")
    agreement = np.mean(np.array(y_fp32) == np.array(y_int8))
    print(f"FP32 vs W8A8 Top-1 Agreement: {agreement * 100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--det-tflite", type=Path, required=True)
    parser.add_argument("--cls-tflite", type=Path, required=True)
    parser.add_argument("--cls-onnx", type=Path, required=False)
    parser.add_argument("--test-dir", type=Path, required=False)
    parser.add_argument("--labels", type=Path, required=False)
    args = parser.parse_args()

    inspect_tflite_io(args.det_tflite)
    inspect_tflite_io(args.cls_tflite)
    if args.cls_onnx and args.test_dir and args.labels:
        labels = [l.strip() for l in args.labels.read_text(encoding="utf-8").splitlines() if l.strip()]
        evaluate_classifier_fidelity(args.cls_onnx, args.cls_tflite, args.test_dir, labels)


if __name__ == "__main__":
    main()
