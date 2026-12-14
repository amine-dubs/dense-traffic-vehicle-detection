import types
from pathlib import Path

import ultralytics

from dtvd.eval.coco import predict_coco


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
