"""lumen2_nogate: LUMEN2 without the DCT gate (docs/DECISIONS.md 2026-12-02)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dcfg.gend.crop import gend_resize  # noqa: E402
from dcfg.gend.train_gend_aug import load_cfg  # noqa: E402
from dcfg.lumen2 import model as M  # noqa: E402
from tests.test_lumen2 import TinyBase, crops, packed_batch  # noqa: E402


def tiny(use_gate: bool):
    torch.manual_seed(0)
    return M.Lumen2Model(TinyBase(), use_gate=use_gate)


def test_params_are_lumen2_minus_gate_and_init_identical():
    a, b = tiny(True), tiny(False)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) - set(sb) == {k for k in sa if k.startswith("gate.")} and set(sb) <= set(sa)
    assert all(torch.equal(sa[k], sb[k]) for k in sb)  # sensor / generator / GenD init bit-identical to LUMEN2
    ca, cb = a.part_param_counts(), b.part_param_counts()
    assert cb["LUMEN parts total"] == ca["LUMEN parts total"] - ca["gate (MLP + 2 LN)"]
    assert not any(k.startswith("gate.") for k in M.trainable_state(b))


def test_identity_at_init_clip_sees_resized_view_and_conditioning_still_works():
    m = tiny(False).eval()
    imgs = crops(4)
    x = packed_batch(imgs)
    x224 = torch.stack([torch.from_numpy(gend_resize(i)).permute(2, 0, 1) for i in imgs]).float() / 255.0
    with torch.no_grad():
        logit, sens, w = m.predict_with_sensor(x)
        assert torch.equal(w, torch.ones_like(w)) and torch.allclose(logit, m.base(x224), atol=1e-4)
        y = m.front(x)[2]
        assert torch.allclose(y, x224, atol=1e-6)
        y0 = m(x)
        m.gen.U.normal_(); m.gen.V.normal_()
        assert not torch.allclose(m(x), y0)  # sensor-conditioned LayerNorm still active


def test_eval_loader_detects_nogate(tmp_path, monkeypatch):
    from dcfg.lumen2 import evaluate_lumen2 as E

    m = tiny(False)
    torch.save({"trainable": M.trainable_state(m), "epoch_1based": 3}, tmp_path / "t.pt")
    monkeypatch.setattr(E, "build_lumen2", lambda dev, conditioning="sensor", use_gate=True: M.Lumen2Model(TinyBase(), conditioning=conditioning, use_gate=use_gate))
    got, _ = E.load_lumen2(tmp_path / "t.pt", "cpu")
    assert got.use_gate is False and got.conditioning == "sensor"


def test_config_identical_to_lumen2_except_ablation():
    a, b = load_cfg("configs/train/lumen2.yaml"), load_cfg("configs/train/lumen2_nogate.yaml")
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == {"run_id", "require_pass_marker", "use_gate", "monday_deadline_utc", "save_every_epoch", "notify_every_epoch"}
    assert b["use_gate"] is False and b["seed"] == 42
