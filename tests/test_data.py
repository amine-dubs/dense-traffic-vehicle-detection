import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from dtvd.data import bdd100k, uadetrac, visdrone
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
        <occlusion><region_overlap left="100" top="100" width="80" height="50" occlusion_id="2" occlusion_status="1"/></occlusion>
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


def test_corruptions_deterministic():
    img = (np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8)
    for name in CORRUPTIONS:
        for s in (1, 5):
            a, b = corrupt(img, name, s, seed=3), corrupt(img, name, s, seed=3)
            assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
