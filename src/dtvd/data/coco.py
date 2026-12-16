"""Generic COCO-json -> YOLO (e.g. AI City 2024 Track 4 / FishEye8K, or any COCO-format traffic set).

Call once per split::

    python -m dtvd.data.convert coco --json train.json --images train/images --split train --out data/processed/fisheye8k
    python -m dtvd.data.convert coco --json test.json  --images test/images  --split val   --out data/processed/fisheye8k

``--keep car bus truck`` restricts / orders the classes (default: all categories in the json).
Existing labels of other splits in ``--out`` are kept; data.yaml is rewritten each time.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from .common import Box, Sample, YoloWriter


def convert(
    src: str | Path | None = None,
    out: str | Path = "",
    json_path: str = "",
    images: str = "",
    split: str = "train",
    keep: list[str] | None = None,
    **kw,
) -> Path:
    d = json.loads(Path(json_path).read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    names = list(keep) if keep else [cats[k] for k in sorted(cats)]
    writer = YoloWriter(out, names, {n: n for n in names}, dataset=Path(json_path).stem, **kw)
    anns = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        anns[a["image_id"]].append(Box(cats[a["category_id"]], x, y, x + w, y + h, occlusion=a.get("iscrowd")))
    for im in tqdm(d["images"], desc=f"COCO {split}"):
        p = Path(images) / im["file_name"]
        if p.exists():
            writer.add(Sample(split, p, Path(im["file_name"]).stem, im["width"], im["height"], anns[im["id"]]))
    # keep the splits converted in earlier calls, in data.yaml and in the statistics
    out = Path(out)
    stats = out / "stats.json"
    earlier = json.loads(stats.read_text())["splits"] if stats.exists() else {}
    for s in ("train", "val", "test"):
        if s != split and (out / "images" / s).exists():
            writer.n_images[s] += 0
    data = writer.finish()
    new = json.loads(stats.read_text())
    new["splits"].update({s: v for s, v in earlier.items() if s != split and s in new["splits"]})
    stats.write_text(json.dumps(new, indent=2))
    return data
