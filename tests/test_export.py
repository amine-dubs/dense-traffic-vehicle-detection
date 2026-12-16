import json
import sys
from pathlib import Path

import pytest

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

    def quantize_int8(fp32, data, n, imgsz, keep_inserted_fp32, calib_method="MinMax"):
        calls["method"] = calib_method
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


def test_the_calibration_method_can_be_chosen(monkeypatch, tmp_path):
    calls = _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path, "--calib-method", "Percentile")
    assert calls["method"] == "Percentile"
    assert {r["format"]: r.get("calib_method") for r in rows} == {
        "PyTorch FP32": None, "ONNX FP32": None, "ONNX INT8": "Percentile", "ONNX INT8, blocks FP32": "Percentile"
    }  # fmt: skip


def test_the_pytorch_rows_can_be_left_out(monkeypatch, tmp_path):
    _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path, "--skip-pytorch")
    assert [r["format"] for r in rows] == ["ONNX FP32", "ONNX INT8", "ONNX FP32", "ONNX INT8, blocks FP32"]


def test_int8_models_can_be_compared_at_more_input_sizes(monkeypatch, tmp_path):
    calls = _fake_pipeline(monkeypatch)
    rows = _run(monkeypatch, tmp_path, "--int8-sizes", "512", "768")
    assert [(r["format"], r["imgsz"]) for r in rows[6:]] == [
        (f, s) for s in (512, 768) for f in ("ONNX INT8", "ONNX INT8, blocks FP32")
    ]
    assert [(n, s) for n, s, *_ in calls["profile"]] == [(6, 640), (2, 512), (2, 768)]


def _int8_output_of_white_pixels(tmp_path, n_images, **kw):
    """Sum of nine white pixels of three channels by a convolution with weights 1, after INT8 quantization. Only one of
    the calibration images is white."""
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from dtvd.export import quantize_int8

    weights = numpy_helper.from_array(np.ones((16, 3, 3, 3), np.float32), "w")
    conv = helper.make_node("Conv", ["images", "w"], ["y"], name="/model.0/conv/Conv", pads=[1, 1, 1, 1])
    act = helper.make_node("Relu", ["y"], ["z"], name="/model.1/act/Relu")
    images = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    out = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 16, 32, 32])
    model = helper.make_model(
        helper.make_graph([conv, act], "g", [images], [out], [weights]), opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.save(model, tmp_path / "m.onnx")
    (tmp_path / "images").mkdir()
    for i in range(n_images):
        cv2.imwrite(str(tmp_path / "images" / f"{i:02d}.png"), np.full((32, 32, 3), 60 if i else 255, np.uint8))
    (tmp_path / "data.yaml").write_text(f"path: {tmp_path.as_posix()}\ntrain: images\nval: images\nnames: [car]\n")
    int8 = quantize_int8(tmp_path / "m.onnx", str(tmp_path / "data.yaml"), n_images, 32, **kw)
    x = {"images": np.ones((1, 3, 32, 32), np.float32)}
    return ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(None, x)[0][0, 0, 16, 16]


def test_int8_weights_do_not_overflow_on_cpus_without_vnni(tmp_path):
    """Without VNNI, ONNX Runtime adds two 8-bit products in 16 bits: two large weights on bright pixels overflow.
    On a CPU with VNNI this test passes with any setting."""
    assert abs(_int8_output_of_white_pixels(tmp_path, 1) - 27) < 0.5


@pytest.mark.parametrize("n_images", [20, 21])
@pytest.mark.parametrize("method", ["MinMax", "Percentile"])
def test_every_calibration_image_counts(tmp_path, method, n_images):
    assert abs(_int8_output_of_white_pixels(tmp_path, n_images, calib_method=method) - 27) < 0.5


@pytest.mark.parametrize("method", ["MinMax", "Percentile"])
def test_the_masks_of_the_state_space_block_do_not_stop_the_calibration(tmp_path, method):
    """SS2D masks with infinity before an exponential, and a histogram cannot hold an infinite value."""
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch

    from dtvd.export import quantize_int8
    from dtvd.models.modules import SS2D

    torch.manual_seed(0)
    block = SS2D(8).eval()
    x = torch.rand(1, 3, 32, 32)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 1), block, torch.nn.Conv2d(8, 4, 1)).eval()
    f = tmp_path / "m.onnx"
    torch.onnx.export(net, x, str(f), input_names=["images"], opset_version=17, dynamo=False)
    import onnx

    m = onnx.load(str(f))
    for n in m.graph.node:  # names as in an exported detector
        n.name = f"/model.0{n.name}"
    onnx.save(m, str(f))
    (tmp_path / "images").mkdir()
    for i in range(3):
        noise = np.random.default_rng(i).integers(0, 255, (32, 32, 3), np.uint8)
        cv2.imwrite(str(tmp_path / "images" / f"{i}.png"), noise)
    (tmp_path / "data.yaml").write_text(f"path: {tmp_path.as_posix()}\ntrain: images\nval: images\nnames: [car]\n")
    int8 = quantize_int8(f, str(tmp_path / "data.yaml"), 3, 32, False, calib_method=method)
    y = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})[0]
    assert np.isfinite(y).all() and np.abs(y - net(x).detach().numpy()).mean() < 0.1
