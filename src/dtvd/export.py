"""Deployment export: merge LoRA -> ONNX FP32 -> static INT8 (ONNX Runtime, QDQ) -> accuracy/speed check.

    python -m dtvd.export --weights runs/visdrone/yolov8n-hybrid/weights/best.pt --imgsz 640 \
        --int8 --calib-data data/processed/visdrone/data.yaml --calib-n 200 --eval --threads 4

    # thesis table: two models, every format, scored on test-dev and timed in turns; INT8 also at other input sizes
    python -m dtvd.export --weights runs/visdrone/{yolov8n,yolov8n-hybrid}/weights/best.pt --int8 --full-int8 \
        --calib-data data/processed/visdrone/data.yaml --eval --split test --threads 4 --int8-sizes 512 768 1024 \
        --out results/visdrone_testdev/export_int8.json

Quantization choices (documented for the thesis):

* Static post-training quantization, QDQ format, per-channel symmetric INT8 weights limited to 7 bits (two 8-bit
  products can overflow on x86 CPUs without VNNI, such as small PCs), UINT8 activations,
  calibration on ``--calib-n`` training images (letterboxed exactly like inference).
* The box-decoding tail of the Detect head (DFL softmax, anchors, concat) stays FP32: it outputs pixel
  coordinates up to ``imgsz`` that do not fit 8 bits.
* The SSM / attention blocks stay in FP32 (mixed precision): their exp / cumsum / division paths are sensitive to
  quantization. ``--full-int8`` also makes a version with these blocks in INT8, to measure what that costs.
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
        self.rewind()

    def get_next(self):
        import cv2

        if self.i >= self.end:
            return None
        img = cv2.imread(str(self.images[self.i]))
        self.i += 1
        img = self.lb(image=img)[..., ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        x = np.ascontiguousarray(img, dtype=np.float32)[None] / 255.0
        return {self.name: x}

    def __len__(self):
        return len(self.images)

    def set_range(self, start_index: int, end_index: int):
        self.i, self.end = start_index, end_index

    def rewind(self):
        self.i, self.end = 0, len(self.images)


def quantize_int8(
    onnx_fp32: Path,
    calib_data: str,
    calib_n: int = 200,
    imgsz: int = 640,
    keep_inserted_fp32: bool = True,
    split: str = "train",
    calib_method: str = "MinMax",
) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry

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
    # the masks of SS2D (Where) hold infinite values, which have no INT8 range
    op_types = sorted((set(QLinearOpsRegistry) | set(QDQRegistry)) - {"Where"})
    quantize_static(
        str(src),
        str(out),
        _CalibReader(imgs, imgsz, input_name),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        reduce_range=True,  # 7-bit weights: without VNNI, 8-bit ones overflow in the 16-bit sums
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod[calib_method],
        # one image at a time: the histogram methods would keep the activations of all images in memory. Not
        # CalibMaxIntermediateOutputs: with MinMax it drops images without reading their range.
        extra_options={"CalibStridedMinMax": 1},
        op_types_to_quantize=op_types,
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


def has_inserted_blocks(onnx_file: Path) -> bool:
    import onnx

    return any("dtvd_post" in n.name for n in onnx.load(str(onnx_file)).graph.node)


def compare(files: list[tuple[str, str]], data: str, split: str, imgsz: int, threads: int | None) -> list[dict]:
    """Accuracy and CPU latency of (model file, format) pairs, one row each."""
    from .eval.coco import evaluate
    from .eval.profile import profile_many

    timed = {r["model"]: r for r in profile_many([f for f, _ in files], imgsz=imgsz, device="cpu", threads=threads)}
    rows = []
    for f, fmt in files:
        # one image per batch: Ultralytics stops the duplicate removal of a batch after 2 s + 0.05 s per image, and on
        # a slow CPU the last images of a larger batch would lose their boxes
        acc = evaluate(f, data, split, imgsz, device="cpu", batch=1)
        keys = ("AP", "AP50", "AP_small", "AP_medium", "AP_large", "AR_small")
        row = {"model": f, "format": fmt, "imgsz": imgsz, "split": split, "threads": threads}
        row.update({k: acc.get(k) for k in keys})
        t = timed.get(f, {})
        row.update({k: t.get(k) for k in ("latency_ms", "latency_spread_ms", "FPS")})
        # a checkpoint file holds FP16 weights; weights_MB is the size of the FP32 model that is scored and timed
        row["size_MB"] = t.get("weights_MB") if f.endswith(".pt") else round(Path(f).stat().st_size / 2**20, 2)
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True, help="trained .pt files")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--int8", action="store_true", help="also produce a static INT8 model")
    ap.add_argument("--calib-data", help="data.yaml for calibration (train split) and --eval")
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--calib-method", default="MinMax", choices=["MinMax", "Percentile", "Entropy"],
                    help="how activation ranges are set; choose it on val, not on the split that is reported")  # fmt: skip
    ap.add_argument("--full-int8", action="store_true", help="hybrids: one more INT8 model, with the blocks in INT8 too")
    ap.add_argument("--int8-sizes", nargs="*", type=int, default=[], help="compare the INT8 models at these sizes too")
    ap.add_argument("--eval", action="store_true", help="compare accuracy + latency of .pt / ONNX FP32 / INT8")
    ap.add_argument("--skip-pytorch", action="store_true", help="do not score the .pt files (same AP as ONNX FP32)")
    ap.add_argument("--split", default="val", help="split scored by --eval")
    ap.add_argument("--threads", type=int, help="CPU threads for latency measurement")
    ap.add_argument("--out", help="summary json")
    a = ap.parse_args()
    if a.int8 and not a.calib_data:
        ap.error("--int8 needs --calib-data")

    rows = []
    for k, imgsz in enumerate([a.imgsz, *a.int8_sizes]):
        files = []
        for w in a.weights:
            fp32 = export_onnx(w, imgsz, a.opset)
            if k == 0:
                files += [(str(fp32), "ONNX FP32")] if a.skip_pytorch else [(str(w), "PyTorch FP32"), (str(fp32), "ONNX FP32")]
            if a.int8:
                hybrid = has_inserted_blocks(fp32)
                int8 = quantize_int8(fp32, a.calib_data, a.calib_n, imgsz, True, calib_method=a.calib_method)
                files.append((str(int8), "ONNX INT8, blocks FP32" if hybrid else "ONNX INT8"))
                if hybrid and a.full_int8:
                    int8 = quantize_int8(fp32, a.calib_data, a.calib_n, imgsz, False, calib_method=a.calib_method)
                    files.append((str(int8), "ONNX INT8"))
        if a.eval:
            new = compare(files, a.calib_data, a.split, imgsz, a.threads)
            rows += [r | {"calib_method": a.calib_method} if "INT8" in r["format"] else r for r in new]
            if a.out:  # after every size, so that a cut run keeps what it has
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
