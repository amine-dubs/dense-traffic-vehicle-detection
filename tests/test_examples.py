import cv2
import numpy as np
import yaml

from dtvd.eval import examples


def _dataset(root, counts):
    """One image per entry of `counts`, with that many labelled vehicles of 20 x 20 px side by side."""
    for sub in ("images/test", "labels/test"):
        (root / sub).mkdir(parents=True)
    for i, n in enumerate(counts):
        cv2.imwrite(str(root / "images/test" / f"{i:02d}.jpg"), np.full((120, 400, 3), 90, np.uint8))
        rows = [f"0 {(30 * k + 15) / 400} {50 / 120} {20 / 400} {20 / 120}" for k in range(n)]
        (root / "labels/test" / f"{i:02d}.txt").write_text("\n".join(rows))
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root), "test": "images/test", "names": {0: "car", 1: "van"}}))
    return data


def test_images_are_picked_by_their_number_of_vehicles(tmp_path):
    data = _dataset(tmp_path, [5, 1, 9, 0, 3, 7, 2, 8, 4, 6, 10])
    picked = examples.pick_images(data, "test", [50, 80, 100])
    assert [n for _, n in picked] == [5, 8, 10]
    assert [p.stem for p, _ in picked] == ["00", "07", "10"]


def test_each_vehicle_is_matched_once_whatever_the_class():
    gt = [[0, 0, 10, 10], [20, 0, 10, 10], [40, 0, 10, 10]]
    dets = [
        {"bbox": [0, 0, 10, 10], "score": 0.9, "category_id": 1},  # right place, other class: found
        {"bbox": [1, 0, 10, 10], "score": 0.8, "category_id": 0},  # the same vehicle again: false alarm
        {"bbox": [20, 4, 10, 10], "score": 0.7, "category_id": 0},  # overlap 0.43: too far off
    ]
    found, missed, false = examples.match(gt, dets)
    assert found == [[0, 0, 10, 10]]
    assert missed == gt[1:]
    assert false == [dets[1]["bbox"], dets[2]["bbox"]]


def test_figure_and_counts(monkeypatch, tmp_path):
    data = _dataset(tmp_path / "ds", [2, 4])
    seen = []

    def predict(model, images, imgsz, device, conf):
        seen.append((imgsz, conf))
        hits = 1 if "a" in model else 2
        return [
            {"image_id": i, "category_id": 0, "bbox": [30 * k + 5, 40, 20, 20], "score": 0.9}
            for i in range(len(images))
            for k in range(hits)
        ]

    monkeypatch.setattr(examples, "predict_coco", predict)
    out = tmp_path / "fig" / "ex.jpg"
    rows = examples.run({"a": "a.pt", "b": "b.pt"}, data, "test", [0, 100], 1024, "cpu", 0.25, out)
    assert [(r["image"], r["model"], r["vehicles"], r["found"], r["false_alarms"]) for r in rows] == [
        ("00", "a", 2, 1, 0),
        ("00", "b", 2, 2, 0),
        ("01", "a", 4, 1, 0),
        ("01", "b", 4, 2, 0),
    ]
    assert seen == [(1024, 0.25)] * 2
    assert out.stat().st_size > 10_000
