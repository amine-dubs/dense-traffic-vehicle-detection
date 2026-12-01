"""Deployment export: merge LoRA -> ONNX FP32 -> static INT8 (ONNX Runtime, QDQ) -> accuracy/speed check.

    python -m dtvd.export --weights runs/visdrone/yolov8n-hybrid/weights/best.pt --imgsz 640 \
        --int8 --calib-data data/processed/visdrone/data.yaml --calib-n 200 --eval --threads 4

Quantization choices (documented for the thesis):

* Static post-training quantization, QDQ format, per-channel symmetric INT8 weights, UINT8 activations,
  calibration on ``--calib-n`` training images (letterboxed exactly like inference).
* The box-decoding tail of the Detect head (DFL softmax, anchors, concat) stays FP32: it outputs pixel
  coordinates up to ``imgsz`` that do not fit 8 bits.
* ``--keep-inserted-fp32`` (default on) keeps the SSM / attention blocks in FP32 (mixed precision): their
  exp / cumsum / division paths are sensitive to quantization. Turn it off to measure full-INT8 impact.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def export_onnx(weights: str, imgsz: int = 640, opset: int = 17, simplify: bool = True) -> Path:
    from ultralytics import YOLO

    from .models.peft import merge_lora

    yolo = YOLO(weights, task="detect")
    n = merge_lora(yolo.model)
    if n:
        print(f"[export] merged {n} LoRA adapters into conv weights")
    out = yolo.export(format="onnx", imgsz=imgsz, opset=opset, simplify=simplify, dynamic=False, half=False)
    return Path(out)


class _CalibReader:
    def __init__(self, images: list[Path], imgsz: int, input_name: str):
        from ultralytics.data.augment import LetterBox

        self.images, self.imgsz, self.name = images, imgsz, input_name
        self.lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
        self.i = 0

    def get_next(self):
        import cv2

        if self.i >= len(self.images):
            return None
        img = cv2.imread(str(self.images[self.i]))
        self.i += 1
        img = self.lb(image=img)[..., ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        x = np.ascontiguousarray(img, dtype=np.float32)[None] / 255.0
        return {self.name: x}

    def rewind(self):
        self.i = 0


def quantize_int8(
    onnx_fp32: Path,
    calib_data: str,
    calib_n: int = 200,
    imgsz: int = 640,
    keep_inserted_fp32: bool = True,
    split: str = "train",
) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    from .eval.coco import split_images

    try:
        imgs = split_images(calib_data, split)
    except KeyError:
        imgs = split_images(calib_data, "val")
    random.Random(0).shuffle(imgs)
    imgs = imgs[:calib_n]

    model = onnx.load(str(onnx_fp32))
    input_name = model.graph.input[0].name
    head = max(
        int(p.split(".")[1])
        for n in model.graph.node
        for p in n.name.split("/")
        if p.startswith("model.") and p.split(".")[1].isdigit()
    )
    exclude = []
    for node in model.graph.node:
        in_head = f"/model.{head}/" in node.name
        if in_head and (node.op_type != "Conv" or "/dfl/" in node.name):
            exclude.append(node.name)  # box decoding tail
        elif keep_inserted_fp32 and "dtvd_post" in node.name:
            exclude.append(node.name)
    pre = onnx_fp32.with_name(onnx_fp32.stem + "_pre.onnx")
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(onnx_fp32), str(pre), skip_symbolic_shape=True)
        src = pre
    except Exception as e:  # pre-processing is an optimisation only
        print(f"[export] quant_pre_process skipped ({e})")
        src = onnx_fp32
    out = onnx_fp32.with_name(onnx_fp32.stem + ("_int8.onnx" if keep_inserted_fp32 else "_int8full.onnx"))
    quantize_static(
        str(src),
        str(out),
        _CalibReader(imgs, imgsz, input_name),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude,
    )
    # copy Ultralytics metadata (names, stride, imgsz, task) so the INT8 model loads with YOLO()/AutoBackend
    q = onnx.load(str(out))
    del q.metadata_props[:]
    q.metadata_props.extend(model.metadata_props)
    onnx.save(q, str(out))
    if src == pre:
        pre.unlink(missing_ok=True)
    print(f"[export] INT8 model: {out} ({len(exclude)} nodes kept FP32, {len(imgs)} calibration images)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="trained .pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--int8", action="store_true", help="also produce a static INT8 model")
    ap.add_argument("--calib-data", help="data.yaml for calibration (train split) and --eval (val split)")
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--full-int8", action="store_true", help="also quantize inserted SSM/attention blocks")
    ap.add_argument("--eval", action="store_true", help="compare accuracy + latency of .pt / ONNX FP32 / INT8")
    ap.add_argument("--threads", type=int, help="CPU threads for latency measurement")
    ap.add_argument("--out", help="summary json")
    a = ap.parse_args()

    fp32 = export_onnx(a.weights, a.imgsz, a.opset)
    models = [a.weights, str(fp32)]
    if a.int8:
        if not a.calib_data:
            ap.error("--int8 needs --calib-data")
        models.append(str(quantize_int8(fp32, a.calib_data, a.calib_n, a.imgsz, not a.full_int8)))
    if a.eval:
        from .eval.coco import evaluate
        from .eval.profile import profile_onnx

        rows = []
        for m in models:
            acc = evaluate(m, a.calib_data, "val", a.imgsz, device="cpu")
            row = {
                "model": m,
                "AP": acc["AP"],
                "AP50": acc["AP50"],
                "AP_small": acc["AP_small"],
                "size_MB": round(Path(m).stat().st_size / 2**20, 2),
            }
            if m.endswith(".onnx"):
                p = profile_onnx(m, a.imgsz, runs=30, warmup=5, threads=a.threads)
                row.update(latency_ms=p["latency_ms"], FPS=p["FPS"])
            rows.append(row)
            print(row)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
