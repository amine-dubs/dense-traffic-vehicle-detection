import types
from pathlib import Path

import ultralytics
import yaml

from dtvd.eval.coco import coco_metrics, predict_coco, split_images


class _FakeYOLO:
    calls = []

    def __init__(self, *a, **k):
        pass

    def predict(self, source, **kw):
        _FakeYOLO.calls.append((list(source), kw))
        for p in source:
            boxes = types.SimpleNamespace(xyxy=types.SimpleNamespace(tolist=lambda: []), cls=None, conf=None)
            boxes.cls = boxes.conf = boxes.xyxy
            yield types.SimpleNamespace(path=p, boxes=boxes)


def test_predict_coco_sends_at_most_batch_images_per_call_with_square_padding(monkeypatch):
    # Ultralytics loads a list source as one batch of len(list), whatever `batch` says, so the chunks must have
    # `batch` images. rect=False keeps the square 640 padding that mixed-shape chunks always got.
    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    _FakeYOLO.calls = []
    images = [Path(f"img{i}.jpg") for i in range(10)]
    predict_coco("m.pt", images, device="cpu", batch=4)
    assert [len(src) for src, _ in _FakeYOLO.calls] == [4, 4, 2]
    assert all(kw["rect"] is False for _, kw in _FakeYOLO.calls)


def test_split_images_reads_a_list_with_spaces_in_the_paths(tmp_path):
    """The default project folder is called "Vehicle detection", so image lists hold paths with a space."""
    images = [tmp_path / "my data" / "images" / "val" / f"{i}.jpg" for i in (1, 2)]
    (tmp_path / "val.txt").write_text("\n".join(map(str, images)) + "\n\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "val": "val.txt", "names": {0: "car"}}))
    assert split_images(tmp_path / "data.yaml", "val") == images


def test_ap_counts_100_detections_per_class_and_ap500_counts_500():
    """150 vehicles in one image, all found: 100 detections per class can only reach a recall of 2/3."""
    boxes = [[20.0 * (i % 15), 20.0 * (i // 15), 10.0, 10.0] for i in range(150)]
    gt = {
        "images": [{"id": 0, "file_name": "a.jpg", "width": 300, "height": 200}],
        "categories": [{"id": 0, "name": "car"}],
        "annotations": [
            {"id": i + 1, "image_id": 0, "category_id": 0, "bbox": b, "area": 100.0, "iscrowd": 0}
            for i, b in enumerate(boxes)
        ],
    }
    dets = [{"image_id": 0, "category_id": 0, "bbox": b, "score": 1 - i / 1000} for i, b in enumerate(boxes)]
    res = coco_metrics(gt, dets)
    assert 0.65 < res["AP"] < 0.68
    assert res["AP@500"] == 1.0
    assert res["per_class_AP"] == {"car": 1.0}
