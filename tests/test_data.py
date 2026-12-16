import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from dtvd.data import bdd100k, coco, uadetrac, visdrone
from dtvd.data.subset import make_subset
from dtvd.eval.corruptions import CORRUPTIONS, corrupt


def _img(path: Path, w=200, h=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 128, np.uint8))


def _labels(out: Path, split: str, stem: str):
    return [r.split() for r in (out / "labels" / split / f"{stem}.txt").read_text().splitlines()]


def test_visdrone(tmp_path):
    d = tmp_path / "raw" / "VisDrone2019-DET-val"
    _img(d / "images" / "a.jpg")
    (d / "annotations").mkdir(parents=True)
    (d / "annotations" / "a.txt").write_text(
        "10,10,20,10,1,4,0,1\n"  # car, partial occlusion
        "50,50,10,10,0,0,0,0\n"  # ignored region
        "100,20,10,30,1,1,0,0\n"  # pedestrian (dropped for vehicles preset)
        "150,40,40,20,1,9,0,2\n"  # bus, heavy occlusion
    )
    out = tmp_path / "out"
    data = yaml.safe_load(visdrone.convert(tmp_path / "raw", out).read_text())
    assert data["val"] == "images/val" and data["names"][0] == "car"
    rows = _labels(out, "val", "a")
    assert [r[0] for r in rows] == ["0", "3"]
    np.testing.assert_allclose([float(v) for v in rows[0][1:]], [0.1, 0.15, 0.1, 0.1], atol=1e-6)
    img = cv2.imread(str(out / "images" / "val" / "a.jpg"))
    assert abs(int(img[55, 55, 0]) - 114) <= 2  # ignored region masked
    meta = (out / "meta" / "val_boxes.csv").read_text()
    assert "partial" in meta and "heavy" in meta


def test_uadetrac(tmp_path):
    seq = tmp_path / "raw" / "Insight-MVT_Annotation_Test" / "MVI_00001"
    for i in (1, 2, 11):
        _img(seq / f"img{i:05d}.jpg", 960, 540)
    xml = tmp_path / "raw" / "DETRAC-Test-Annotations-XML" / "MVI_00001.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text("""<sequence name="MVI_00001"><sequence_attribute camera_state="stable" sence_weather="night"/>
        <ignored_region><box left="0" top="0" width="10" height="10"/></ignored_region>
        <frame density="1" num="1"><target_list><target id="1"><box left="100" top="100" width="100" height="50"/>
        <attribute orientation="0" speed="0" trajectory_length="1" truncation_ratio="0" vehicle_type="bus"/>
        <occlusion><region_overlap left="100" top="100" width="80" height="50" occlusion_id="2" occlusion_status="0"/></occlusion>
        </target></target_list></frame>
        <frame density="0" num="2"><target_list/></frame>
        <frame density="0" num="11"><target_list/></frame></sequence>""")
    out = tmp_path / "out"
    data = yaml.safe_load(uadetrac.convert(tmp_path / "raw", out, stride=10).read_text())
    assert data["val"] == "images/test"
    assert sorted(p.stem for p in (out / "labels" / "test").glob("*.txt")) == [
        "MVI_00001_img00001",
        "MVI_00001_img00011",
    ]
    assert _labels(out, "test", "MVI_00001_img00001")[0][0] == "1"  # bus
    assert "heavy" in (out / "meta" / "test_boxes.csv").read_text()  # 80 % occluded
    assert (out / "splits" / "test_weather_night.txt").exists()


def _uadetrac_frame(tmp_path, targets: str, ignored: str = ""):
    """Convert one training frame with these targets; returns (labels, meta rows, stats)."""
    _img(tmp_path / "raw" / "MVI_00001" / "img00001.jpg", 960, 540)
    xml = tmp_path / "raw" / "DETRAC-Train-Annotations-XML" / "MVI_00001.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text(
        f"""<sequence name="MVI_00001"><ignored_region>{ignored}</ignored_region>
        <frame density="2" num="1"><target_list>{targets}</target_list></frame></sequence>"""
    )
    uadetrac.convert(tmp_path / "raw", tmp_path / "out")
    with open(tmp_path / "out" / "meta" / "train_boxes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    stats = json.loads((tmp_path / "out" / "stats.json").read_text())
    return _labels(tmp_path / "out", "train", "MVI_00001_img00001"), rows, stats


def _target(tid, left, top, width, height, overlap=""):
    return f"""<target id="{tid}"><box left="{left}" top="{top}" width="{width}" height="{height}"/>
        <attribute truncation_ratio="0" vehicle_type="car"/><occlusion>{overlap}</occlusion></target>"""


@pytest.mark.parametrize(
    "targets, levels",
    [
        (  # MVI_39311: status 1, the target is in front and hides vehicle 5 (12.6 % of its box)
            _target(4, 262.4, 237.87, 94.87, 71.4, '<region_overlap left="348.8" top="238.93" width="8.47" '
                    'height="34.07" occlusion_id="5" occlusion_status="1"/>')
            + _target(5, 348.8, 238.93, 67.13, 34.07),
            ["none", "partial"],
        ),
        (  # MVI_39371: status 0, the target is behind vehicle 4 (60 % of its box hidden)
            _target(3, 752, 332.8, 208, 164.2, '<region_overlap left="752" top="397.87" width="208" height="99.13" '
                    'occlusion_id="4" occlusion_status="0"/>')
            + _target(4, 702.93, 397.87, 257.07, 142.13),
            ["heavy", "none"],
        ),
        (  # MVI_40761: status -1, the target is hidden by the background (12 %)
            _target(9, 702.08, 115.2, 95.29, 33.0, '<region_overlap left="702" top="128" width="19" height="21" '
                    'occlusion_id="0" occlusion_status="-1"/>'),
            ["partial"],
        ),
    ],
)  # fmt: skip
def test_uadetrac_occlusion_goes_to_the_hidden_vehicle(tmp_path, targets, levels):
    _, rows, _ = _uadetrac_frame(tmp_path, targets)
    assert [r["occ_level"] for r in rows] == levels


def test_uadetrac_drops_vehicles_inside_painted_regions(tmp_path):
    """Ignored regions are painted grey. A vehicle with half of its box or more under them cannot be learned or scored
    (the official toolkit leaves it out too). Two overlapping regions must not count twice."""
    targets = _target(1, 100, 100, 100, 50) + _target(2, 400, 100, 100, 50) + _target(3, 700, 100, 100, 50)
    ignored = (
        '<box left="100" top="100" width="60" height="50"/>'  # vehicle 1: 60 % covered
        '<box left="400" top="100" width="30" height="50"/><box left="400" top="100" width="30" height="50"/>'  # 2: 30 %
    )
    labels, rows, stats = _uadetrac_frame(tmp_path, targets, ignored)
    assert [round(float(r[1]) * 960) for r in labels] == [450, 750]  # centres of vehicles 2 and 3
    assert len(rows) == 2
    assert stats["dropped_annotations"] == {"<ignored region>": 1}


def test_uadetrac_val_from_train_sequences(tmp_path):
    for n in range(1, 5):
        seq = tmp_path / "raw" / "Insight-MVT_Annotation_Train" / f"MVI_0000{n}"
        _img(seq / "img00001.jpg", 960, 540)
        xml = tmp_path / "raw" / "DETRAC-Train-Annotations-XML" / f"MVI_0000{n}.xml"
        xml.parent.mkdir(parents=True, exist_ok=True)
        xml.write_text(f"""<sequence name="MVI_0000{n}"><sequence_attribute camera_state="stable" sence_weather="sunny"/>
            <frame density="0" num="1"><target_list/></frame></sequence>""")
    out = tmp_path / "out"
    data = yaml.safe_load(uadetrac.convert(tmp_path / "raw", out, stride=10, val_every=2).read_text())
    assert data["train"] == "images/train" and data["val"] == "images/val"
    # whole sequences go to val (every 2nd train sequence, sorted), never single frames
    assert sorted(p.stem for p in (out / "labels" / "val").glob("*.txt")) == ["MVI_00002_img00001", "MVI_00004_img00001"]
    assert sorted(p.stem for p in (out / "labels" / "train").glob("*.txt")) == ["MVI_00001_img00001", "MVI_00003_img00001"]


def test_bdd100k(tmp_path):
    _img(tmp_path / "raw" / "images" / "100k" / "val" / "x.jpg", 1280, 720)
    lbl = tmp_path / "raw" / "labels" / "det_20" / "det_val.json"
    lbl.parent.mkdir(parents=True)
    lbl.write_text(
        json.dumps(
            [
                {
                    "name": "x.jpg",
                    "attributes": {"weather": "rainy", "timeofday": "night", "scene": "city street"},
                    "labels": [
                        {
                            "category": "car",
                            "box2d": {"x1": 0, "y1": 0, "x2": 128, "y2": 72},
                            "attributes": {"occluded": True},
                        },
                        {"category": "traffic sign", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
                        {"category": "motor", "box2d": {"x1": 10, "y1": 10, "x2": 20, "y2": 20}},
                    ],
                }
            ]
        )
    )
    out = tmp_path / "out"
    bdd100k.convert(tmp_path / "raw", out)
    assert [r[0] for r in _labels(out, "val", "x")] == ["0", "4"]  # car, motorcycle (alias of motor)
    assert (out / "splits" / "val_weather_rainy.txt").exists()
    assert (out / "splits" / "val_timeofday_night.txt").exists()


def test_coco_split_by_split_keeps_the_statistics_of_both(tmp_path):
    for split, n in (("train", 3), ("val", 2)):
        boxes = [{"image_id": i, "category_id": 1, "bbox": [10, 10, 20, 20]} for i in range(n)]
        files = [{"id": i, "file_name": f"{split}{i}.jpg", "width": 200, "height": 100} for i in range(n)]
        for f in files:
            _img(tmp_path / split / f["file_name"])
        d = {"images": files, "annotations": boxes, "categories": [{"id": 1, "name": "car"}]}
        (tmp_path / f"{split}.json").write_text(json.dumps(d))
        coco.convert(
            out=tmp_path / "out", json_path=str(tmp_path / f"{split}.json"), images=str(tmp_path / split), split=split
        )
    stats = json.loads((tmp_path / "out" / "stats.json").read_text())["splits"]
    assert {s: (v["images"], v["boxes"]) for s, v in stats.items()} == {"train": (3, 3), "val": (2, 2)}


def test_subset_of_a_list_with_spaces_and_without_symlinks(monkeypatch, tmp_path):
    """Windows without developer mode refuses symlinks, and image lists hold paths of "Vehicle detection"."""

    def refused(*a, **k):
        raise OSError(1314, "a required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refused)
    root = tmp_path / "Vehicle detection" / "ds"
    images = [root / "images" / "val" / f"{i}.jpg" for i in range(3)]
    for f in images:
        _img(f)
        lbl = root / "labels" / "val" / f"{f.stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.1 0.1\n")
    (root / "meta").mkdir()
    (root / "meta" / "val_boxes.csv").write_text("image,box,occ_level\n0,0,none\n")
    (root / "val.txt").write_text("\n".join(map(str, images)) + "\n")
    (root / "data.yaml").write_text(yaml.safe_dump({"path": str(root), "val": "val.txt", "names": {0: "car"}}))

    data = make_subset(str(root / "data.yaml"), str(tmp_path / "mini"), train=2, val=1, source_split="val")

    assert len(list((data.parent / "images").rglob("*.jpg"))) == len(list((data.parent / "labels").rglob("*.txt"))) == 3
    assert (data.parent / "meta" / "val_boxes.csv").read_text().startswith("image,box")


def test_corruptions_deterministic():
    img = (np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8)
    for name in CORRUPTIONS:
        for s in (1, 5):
            a, b = corrupt(img, name, s, seed=3), corrupt(img, name, s, seed=3)
            assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
