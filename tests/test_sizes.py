import csv
from pathlib import Path

import yaml

from dtvd.eval import sizes


def _fake_eval(monkeypatch, tmp_path):
    """Replace prediction and scoring: AP of a run = imgsz / 10000, so each row shows which size produced it."""
    calls = {"gt": 0, "predict": [], "off": []}
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "test": "images", "names": {0: "car"}}))
    monkeypatch.setattr(sizes, "split_images", lambda d, s: [Path("a.jpg"), Path("b.jpg")])

    def gt(images, names):
        calls["gt"] += 1
        return {"images": [], "annotations": [], "categories": []}

    def predict(model, images, imgsz, device, batch):
        calls["predict"].append((model, imgsz))
        return [{"imgsz": imgsz}]

    def off(src, keys, out):
        calls["off"].append((src, list(keys)))
        return Path(out)

    monkeypatch.setattr(sizes, "build_coco_gt", gt)
    monkeypatch.setattr(sizes, "predict_coco", predict)
    monkeypatch.setattr(sizes, "coco_metrics", lambda g, d: {k: d[0]["imgsz"] / 10000 for k in sizes.KEYS})
    monkeypatch.setattr(sizes, "checkpoint_with_gates_off", off)
    return calls, str(data)


def _rows(out: Path) -> list[dict]:
    return list(csv.DictReader(out.read_text().splitlines()))


def test_sizes_scores_every_size_with_one_ground_truth(monkeypatch, tmp_path):
    calls, data = _fake_eval(monkeypatch, tmp_path)
    out = tmp_path / "sizes" / "m.csv"
    sizes.run("m.pt", "m", data, "test", [512, 640], out)
    rows = [(r["model"], int(r["imgsz"]), float(r["AP"])) for r in _rows(out)]
    assert rows == [("m", 512, 0.0512), ("m", 640, 0.064)]
    assert calls["gt"] == 1
    assert calls["predict"] == [("m.pt", 512), ("m.pt", 640)]


def test_sizes_skips_sizes_already_in_the_csv(monkeypatch, tmp_path):
    calls, data = _fake_eval(monkeypatch, tmp_path)
    out = tmp_path / "m.csv"
    sizes.run("m.pt", "m", data, "test", [512], out)
    sizes.run("m.pt", "m", data, "test", [512, 640], out)
    assert [s for _, s in calls["predict"]] == [512, 640]
    assert [int(r["imgsz"]) for r in _rows(out)] == [512, 640]


def test_sizes_scores_one_copy_with_the_given_gates_off(monkeypatch, tmp_path):
    calls, data = _fake_eval(monkeypatch, tmp_path)
    off = ["L18.GCBlock#0", "L21.GCBlock#0"]
    out = tmp_path / "core.csv"
    sizes.run("hybrid.pt", "core", data, "test", [512, 640], out, off=off)
    assert calls["off"] == [("hybrid.pt", off)]
    assert len(calls["predict"]) == 2 and all(m != "hybrid.pt" for m, _ in calls["predict"])
    assert {r["off"] for r in _rows(out)} == {"L18.GCBlock#0 L21.GCBlock#0"}
