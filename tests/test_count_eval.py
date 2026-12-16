import csv

import cv2
import numpy as np
import pytest

from dtvd.app import count_eval

YS = [200, 250, 300, 350, 400]  # centres of a vehicle that drives down the image, frame by frame


def _target(tid, x, y, kind="car"):
    return (
        f'<target id="{tid}"><box left="{x}" top="{y - 20}" width="60" height="40"/>'
        f'<attribute vehicle_type="{kind}" truncation_ratio="0"/></target>'
    )


@pytest.fixture
def raw(tmp_path):
    """One test sequence of 5 frames: car 1 drives down, bus 2 drives up, van 3 drives down inside an ignored region."""
    ann, seq = tmp_path / "raw/DETRAC-Test-Annotations-XML", tmp_path / "raw/Insight-MVT_Annotation_Test/MVI_1"
    ann.mkdir(parents=True)
    seq.mkdir(parents=True)
    frames = ""
    for k, y in enumerate(YS):
        targets = _target(1, 100, y) + _target(2, 300, 600 - y, "bus") + _target(3, 720, y, "van")
        frames += f'<frame num="{k + 1}" density="3"><target_list>{targets}</target_list></frame>'
        cv2.imwrite(str(seq / f"img{k + 1:05d}.jpg"), np.full((540, 960, 3), 200, np.uint8))
    (ann / "MVI_1.xml").write_text(
        '<sequence name="MVI_1"><sequence_attribute camera_state="stable" sence_weather="rainy"/>'
        f'<ignored_region><box left="700" top="0" width="260" height="540"/></ignored_region>{frames}</sequence>'
    )
    return tmp_path / "raw"


def _fake_tracker(seen, every=1):
    """Follows only the car, under its own track number and another class."""

    def make_tracker(model, **kw):
        ys = iter(YS[::every])

        def track(img):
            seen.append(img.copy())
            y = next(ys)
            return [7], np.array([[100.0, y - 20, 160, y + 20]]), ["truck"]

        return track

    return make_tracker


def test_counts_are_compared_with_the_true_tracks(monkeypatch, raw, tmp_path):
    seen = []
    monkeypatch.setattr(count_eval, "make_tracker", _fake_tracker(seen))
    (r,) = count_eval.run("m.pt", raw, tmp_path / "counts.csv", line="0,0.6,1,0.6", step=1)
    assert (r["sequence"], r["weather"], r["frames"]) == ("MVI_1", "rainy", 5)
    # the van is inside the ignored region, so it is not a missed vehicle; the bus is
    assert r["true_in"] + r["true_out"] == 2 and r["true_in"] == r["true_out"] == 1
    assert sorted([r["counted_in"], r["counted_out"]]) == [0, 1]
    assert (seen[0][100, 800] == 114).all() and (seen[0][100, 100] == 200).all()  # the ignored region is painted
    s = count_eval.summary([r])
    assert (s["true"], s["counted"], s["error"]) == (2, 1, 0.5)


def test_two_wrong_directions_do_not_cancel_out():
    rows = [
        {"true_in": 10, "true_out": 10, "counted_in": 12, "counted_out": 8, "weather": "sunny", "ms_per_frame": 50.0},
        {"true_in": 20, "true_out": 0, "counted_in": 16, "counted_out": 0, "weather": "night", "ms_per_frame": 60.0},
    ]
    s = count_eval.summary(rows)
    assert (s["true"], s["counted"], s["error"]) == (40, 36, 0.2)
    assert s["error_per_weather"] == {"night": 0.2, "sunny": 0.2}
    assert s["ms_per_frame"] == 55.0


def test_frames_can_be_skipped_and_finished_sequences_are_kept(monkeypatch, raw, tmp_path):
    seen, out = [], tmp_path / "counts.csv"
    monkeypatch.setattr(count_eval, "make_tracker", _fake_tracker(seen, every=2))
    (first,) = count_eval.run("m.pt", raw, out, line="0,0.6,1,0.6", step=2)
    assert len(seen) == 3 and first["frames"] == 3
    assert first["true_in"] + first["true_out"] == 2  # the true count uses every frame
    (again,) = count_eval.run("m.pt", raw, out, line="0,0.6,1,0.6", step=2)
    assert len(seen) == 3 and again == first  # read back from the file
    assert len(list(csv.DictReader(out.open()))) == 1


def test_two_and_three_wheelers_are_not_counted():
    """UA-DETRAC annotates cars, buses, vans and trucks only, so a motorbike that is counted would be a false error."""
    names = {0: "car", 1: "van", 2: "truck", 3: "bus", 4: "motor", 5: "tricycle", 6: "awning-tricycle"}
    assert count_eval.class_ids(names) == [0, 1, 2, 3]
    assert count_eval.class_ids({0: "car", 1: "bus", 2: "van", 3: "others"}) == [0, 1, 2, 3]
    assert count_eval.class_ids({2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}) == [2, 5, 7]
