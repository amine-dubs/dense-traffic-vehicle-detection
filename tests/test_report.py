import json

from dtvd.report import build_table


def _coco(path, weights, ap):
    path.write_text(json.dumps({"model": weights, "AP": ap, "AP50": ap + 0.1}))


def test_best_and_last_checkpoints_of_one_model_get_separate_rows(tmp_path):
    _coco(tmp_path / "m_coco.json", "runs/ds/m/weights/best.pt", 0.45)
    _coco(tmp_path / "m_last_coco.json", "runs/ds/m/weights/last.pt", 0.38)

    t = build_table(tmp_path).set_index("model")

    assert t.loc["m", "AP"] == 0.45
    assert t.loc["m (last)", "AP"] == 0.38
