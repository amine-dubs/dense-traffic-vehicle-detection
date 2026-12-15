import io
from copy import deepcopy

import pytest
import torch
from ultralytics.nn.tasks import DetectionModel

from dtvd.models.builder import REPO_ROOT, apply_inserts, build_hybrid, gate_summary, layer_info, load_spec, zero_gates
from dtvd.models.peft import ConvLoRA, apply_freeze, apply_lora, merge_lora

INSERTS = [
    {"module": "SS2D", "after": "backbone_end", "args": {"directions": 4}},
    {"module": "LinearAttention2D", "after": "p3"},
    {"module": "GCBlock", "after": "neck_outputs"},
    {"module": "ECA", "after": [4]},
]


@pytest.fixture(scope="module")
def base():
    return DetectionModel("yolov8n.yaml", nc=5, verbose=False).eval()


def test_symbolic_layers(base):
    g = layer_info(base)["groups"]
    assert g["backbone_end"] == [9] and g["neck_outputs"] == [15, 18, 21]
    assert g["p3"] == [15] and g["p5"] == [21]


def test_hybrid_equals_base_at_init(base):
    m = deepcopy(base)
    log = apply_inserts(m, INSERTS)
    assert len(log) == 6
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], base(x)[0])


def test_hybrid_pickle_roundtrip(base):
    m = deepcopy(base)
    apply_inserts(m, INSERTS)
    for n, p in m.named_parameters():
        if n.endswith("gamma"):
            p.data.fill_(0.5)
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    m2 = torch.load(buf, weights_only=False)
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], m2(x)[0])
        assert not torch.allclose(m(x)[0], base(x)[0])


def test_lora_merge_is_exact(base):
    m = deepcopy(base)
    apply_lora(m, {"mode": "lora", "rank": 4, "layers": "all"})
    assert sum(isinstance(x, ConvLoRA) for x in m.modules()) > 10
    for x in m.modules():
        if isinstance(x, ConvLoRA):
            torch.nn.init.normal_(x.lora_up.weight, std=0.02)
    m.eval()
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        y = m(x)[0]
        assert merge_lora(m) > 10
        torch.testing.assert_close(m(x)[0], y, rtol=1e-4, atol=1e-4)
    assert not any("lora" in n for n, _ in m.named_parameters())


def test_peft_freezing(base):
    m = deepcopy(base)
    apply_inserts(m, INSERTS[:1])
    apply_lora(m, {"mode": "lora", "layers": "neck"})
    tr, tot = apply_freeze(m, {"mode": "lora", "train_head": "last"})
    assert 0 < tr < 0.25 * tot
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert all(("lora_" in n) or (".dtvd_post." in n) or n.startswith("model.22.") for n in names)
    assert not any(".dfl" in n for n in names)


def test_build_hybrid_from_dict_spec():
    m, spec = build_hybrid({"base": "yolov8n.yaml", "inserts": INSERTS[:2]}, nc=3, verbose=False)
    assert m.dtvd_spec["inserts"] == INSERTS[:2]
    assert m.eval()(torch.rand(1, 3, 128, 128))[0].shape[1] == 4 + 3


def test_gate_summary(base):
    m = deepcopy(base)
    apply_inserts(m, INSERTS)
    g = gate_summary(m)
    assert len(g) == 6 and all(v == 0.0 for v in g.values())
    assert "L9.SS2D#0" in g and "L15.GCBlock#1" in g


def test_g001_spec_is_the_hybrid_with_every_gate_started_open():
    specs = REPO_ROOT / "configs" / "models"
    plain, _ = build_hybrid(specs / "yolov8n-hybrid.yaml", load_pretrained=False, verbose=False)
    opened, spec = build_hybrid(specs / "yolov8n-hybrid-g001.yaml", load_pretrained=False, verbose=False)
    assert spec["name"] == "yolov8n-hybrid-g001"
    assert list(gate_summary(opened)) == list(gate_summary(plain))
    assert set(gate_summary(plain).values()) == {0.0}
    assert list(gate_summary(opened).values()) == pytest.approx([0.01] * 5)


@pytest.mark.parametrize("name, lr_mult", [("yolov8n-hybrid-groups", 1), ("yolov8n-hybrid-groups-lr3", 3), ("yolov8n-hybrid-groups-lr10", 10)])
def test_optimizer_group_specs_are_the_hybrid_with_an_optim_section(name, lr_mult):
    specs = REPO_ROOT / "configs" / "models"
    plain = load_spec(specs / "yolov8n-hybrid.yaml")
    spec = load_spec(specs / f"{name}.yaml")
    assert spec.pop("optim") == {"lr_mult": lr_mult}
    assert {k: v for k, v in spec.items() if k != "name"} == {k: v for k, v in plain.items() if k != "name"}


def test_core_spec_scores_as_the_hybrid_with_the_p4_p5_gcblocks_off():
    # the trained yolov8n-hybrid, with the gates of the two blocks it does not use set to 0, is yolov8n-hybrid-core
    specs = REPO_ROOT / "configs" / "models"
    hybrid, _ = build_hybrid(specs / "yolov8n-hybrid.yaml", load_pretrained=False, verbose=False)
    core, spec = build_hybrid(specs / "yolov8n-hybrid-core.yaml", load_pretrained=False, verbose=False)
    dropped = ["L18.GCBlock#0", "L21.GCBlock#0"]
    assert spec["name"] == "yolov8n-hybrid-core"
    assert list(gate_summary(core)) == [k for k in gate_summary(hybrid) if k not in dropped]
    for n, p in hybrid.named_parameters():
        if n.endswith("gamma"):
            p.data.fill_(0.5)
    zero_gates(hybrid, dropped)
    missing, unexpected = core.load_state_dict(hybrid.state_dict(), strict=False)
    assert not missing and unexpected
    assert all(k.startswith(("model.18.dtvd_post.", "model.21.dtvd_post.")) for k in unexpected)
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        torch.testing.assert_close(core.eval()(x)[0], hybrid.eval()(x)[0])


def test_yolov8s_specs_put_the_core_blocks_on_yolov8s():
    specs = REPO_ROOT / "configs" / "models"
    plain, core = load_spec(specs / "yolov8s.yaml"), load_spec(specs / "yolov8s-hybrid-core.yaml")
    assert (plain["base"], plain["pretrained"], plain["inserts"]) == ("yolov8s.yaml", "yolov8s.pt", [])
    assert (core["base"], core["pretrained"]) == ("yolov8s.yaml", "yolov8s.pt")
    assert core["inserts"] == load_spec(specs / "yolov8n-hybrid-core.yaml")["inserts"]
    m, _ = build_hybrid(specs / "yolov8s-hybrid-core.yaml", load_pretrained=False, verbose=False)
    assert list(gate_summary(m)) == ["L9.SS2D#0", "L15.SS2D#0", "L15.GCBlock#1"]


def _hybrid_with_open_gates(base):
    m = deepcopy(base)
    apply_inserts(m, INSERTS)
    for n, p in m.named_parameters():
        if n.endswith("gamma"):
            p.data.fill_(0.5)
    return m


def test_zero_gates_selected_blocks(base):
    from dtvd.models.builder import zero_gates

    m = _hybrid_with_open_gates(base)
    keys = list(gate_summary(m))
    assert zero_gates(m, [keys[0]]) == [keys[0]]
    g = gate_summary(m)
    assert g[keys[0]] == 0 and all(g[k] == 0.5 for k in keys[1:])
    with pytest.raises(KeyError):
        zero_gates(m, ["L99.SS2D#0"])


def test_zero_all_gates_gives_base_output(base):
    from dtvd.models.builder import zero_gates

    m = _hybrid_with_open_gates(base)
    assert len(zero_gates(m, ["all"])) == 6
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], base(x)[0])


def test_checkpoint_with_gates_off(base, tmp_path):
    from dtvd.eval.gates_off import checkpoint_with_gates_off

    m = _hybrid_with_open_gates(base)
    keys = list(gate_summary(m))
    src = tmp_path / "best.pt"
    torch.save({"model": m, "ema": None, "epoch": -1}, src)
    out = checkpoint_with_gates_off(src, [keys[1]], tmp_path / "off.pt")
    g = gate_summary(torch.load(out, weights_only=False)["model"])
    assert g[keys[1]] == 0 and g[keys[0]] == 0.5
    assert gate_summary(torch.load(src, weights_only=False)["model"])[keys[1]] == 0.5  # source untouched


def test_blocks_only_trains_only_inserted_blocks(base):
    m = deepcopy(base)
    apply_inserts(m, INSERTS)
    tr, tot = apply_freeze(m, {"mode": "blocks_only", "train_head": False})
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all(".dtvd_post." in n for n in trainable)
    assert tr == sum(p.numel() for n, p in m.named_parameters() if ".dtvd_post." in n) < tot
