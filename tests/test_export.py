import json
import sys
from pathlib import Path

import dtvd.eval.coco
import dtvd.eval.profile
from dtvd import export


def _fake_pipeline(monkeypatch):
    """Stand-ins for the slow steps. Returns the recorded calls."""
    calls = {"eval": [], "profile": [], "int8": []}

    def export_onnx(weights, imgsz, opset):
        f = Path(weights).with_suffix(".onnx")
        f.write_bytes(b"x" * 2**20)
        return f

    def quantize_int8(fp32, data, n, imgsz, keep_inserted_fp32):
        calls["int8"].append((Path(fp32).parent.parent.name, imgsz, keep_inserted_fp32))
        f = fp32.with_name(fp32.stem + ("_int8.onnx" if keep_inserted_fp32 else "_int8full.onnx"))
        f.write_bytes(b"x")
        return f

    def evaluate(model, data, split, imgsz, device, batch):
        calls["eval"].append((split, imgsz, device, batch))
        return {k: 0.2 for k in ("AP", "AP50", "AP_small", "AP_medium", "AP_large", "AR_small")}

    def profile_many(models, **kw):
        calls["profile"].append((len(models), kw["imgsz"], kw["device"], kw["threads"]))
        row = {"FPS": 100.0, "latency_spread_ms": 0.5, "weights_MB": 12.0}
        return [{"model": m, "latency_ms": 10.0 + i, **row} for i, m in enumerate(models)]

    monkeypatch.setattr(export, "export_onnx", export_onnx)
    monkeypatch.setattr(export, "quantize_int8", quantize_int8)
    monkeypatch.setattr(export, "has_inserted_blocks", lambda f: "hybrid" in str(f))
    monkeypatch.setattr(dtvd.eval.coco, "evaluate", evaluate)
    monkeypatch.setattr(dtvd.eval.profile, "profile_many", profile_many)
    return calls


def _run(monkeypatch, tmp_path, *args):
    weights = [tmp_path / m / "weights" / "best.pt" for m in ("yolov8n", "yolov8n-hybrid")]
    for w in weights:
        w.parent.mkdir(parents=True)
        w.write_bytes(b"x" * 3 * 2**20)
    out = tmp_path / "export_int8.json"
    argv = ["export", "--weights", *map(str, weights), "--int8", "--calib-data", "d.yaml", "--eval", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, *args])
    export.main()
    return json.loads(out.read_text())


def test_every_format_of_every_model_is_scored_and_timed_in_one_go(monkeypatch, tmp_path):
    calls = _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path, "--full-int8", "--split", "test", "--threads", "4")
    assert [(Path(r["model"]).parent.parent.name, r["format"]) for r in rows] == [
        ("yolov8n", "PyTorch FP32"),
        ("yolov8n", "ONNX FP32"),
        ("yolov8n", "ONNX INT8"),
        ("yolov8n-hybrid", "PyTorch FP32"),
        ("yolov8n-hybrid", "ONNX FP32"),
        ("yolov8n-hybrid", "ONNX INT8, blocks FP32"),
        ("yolov8n-hybrid", "ONNX INT8"),
    ]
    assert calls["profile"] == [(7, 640, "cpu", 4)]  # one call: the models take turns, so machine drift hits all alike
    # one image at a time: on a slow CPU the time limit of a larger batch drops the boxes of its last images
    assert set(calls["eval"]) == {("test", 640, "cpu", 1)}
    assert [r["latency_ms"] for r in rows] == [10.0 + i for i in range(7)]
    assert all(r["AP"] == 0.2 and r["imgsz"] == 640 for r in rows)
    # the checkpoint file holds FP16 weights, half the size of the FP32 model that is scored and timed
    assert [r["size_MB"] for r in rows[:2]] == [12.0, 1.0]


def test_without_full_int8_the_inserted_blocks_stay_fp32(monkeypatch, tmp_path):
    calls = _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path)
    assert [r["format"] for r in rows][-1] == "ONNX INT8, blocks FP32"
    assert all(keep for _, _, keep in calls["int8"])


def test_int8_models_can_be_compared_at_more_input_sizes(monkeypatch, tmp_path):
    calls = _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path, "--int8-sizes", "512", "768")
    assert [(r["format"], r["imgsz"]) for r in rows[6:]] == [
        (f, s) for s in (512, 768) for f in ("ONNX INT8", "ONNX INT8, blocks FP32")
    ]
    assert [(n, s) for n, s, *_ in calls["profile"]] == [(6, 640), (2, 512), (2, 768)]
