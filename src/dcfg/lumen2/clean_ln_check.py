"""Clean-image LayerNorm check (EXPLORATORY, never a claim) -> results/lumen2/clean_ln_check.md (+ .json).

    python -m dcfg.lumen2.clean_ln_check [--per-video 4]

Question: why does LUMEN2 gain on CLEAN DFD (+0.018 vs GenD-aug, +0.020 vs uncond) although its sensor flags few clean frames?

1. Per-image LayerNorm modulation of LUMEN2 (and the constant one of uncond): relative size ||dgamma|| / ||gamma||, ||dbeta|| / ||beta||
   per LayerNorm group, and the between-image spread ||dgamma_i - mean dgamma|| / ||gamma||. Only the sensor + LN generator are run
   (no CLIP), on a fixed linspace subset of frames per video.
2. Effective LayerNorm distance from public GenD per layer group: ||(gamma_m + dgamma_i) - gamma_pub|| / ||gamma_pub|| (same for beta),
   for GenD-aug (no modulation), uncond (constant modulation) and LUMEN2 (per image); also LUMEN2's shared part alone.
3. Sensor presence probabilities on clean (from the saved full-eval sensor outputs).
4. Correlation of P(fake) with public GenD on DFD clean (from the saved full-eval score files; Pearson on logits + Spearman).
Conditions: FF++ clean, DFD clean, the 5 heavy conditions, c40.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dcfg.data.degradations import load_conditions
from dcfg.eval.evaluate import CONDITIONS_YAML, ConditionDataset, condition_comp
from dcfg.lumen2.evaluate_lumen2 import SubsetSource
from dcfg.lumen2.model import Lumen2Model, build_lumen2, load_trainable, pack_views, unpack_views
from dcfg.paths import DATA_ROOT, RESULTS_ROOT

W = RESULTS_ROOT / "weights"
CONDS = ["clean", "jpeg_q10", "blur_s4", "noise_s20", "resize_0.25", "mixed_heavy", "c40"]
GROUPS = {"pre": [0], "blocks 0-7": list(range(1, 17)), "blocks 8-15": list(range(17, 33)), "blocks 16-23": list(range(33, 49)), "post": [49]}


def ln_params(m: Lumen2Model) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.stack([l.weight.detach().float().cpu() for l in m.cond_lns]), torch.stack([l.bias.detach().float().cpu() for l in m.cond_lns]))


def load(path: Path | None, conditioning: str = "sensor") -> Lumen2Model:
    m = build_lumen2("cpu", conditioning=conditioning)
    if path is not None:
        load_trainable(m, torch.load(path, map_location="cpu", weights_only=False)["trainable"])
    return m.eval()


def gend_aug_ln(pub: Lumen2Model) -> tuple[torch.Tensor, torch.Tensor]:
    sd = torch.load(W / "gend_aug_best_trainable.pt", map_location="cpu", weights_only=False)["trainable"]
    own = pub.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            own["base." + k].copy_(v)
    return ln_params(pub)


@torch.no_grad()
def modulation(m: Lumen2Model, source: Any, cond: Any, dev: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """(dgamma (N,L,D), dbeta (N,L,D)) in fp16 on CPU + presence probs (N,4) for every frame of the subset."""
    recs = source.records("test", condition_comp(cond))
    ld = DataLoader(ConditionDataset(source, recs, cond, post_transform=pack_views), batch_size=64, num_workers=5)
    dgs, dbs, ps = [], [], []
    for x in ld:
        x = (x[0] if isinstance(x, (list, tuple)) else x).to(dev).float() / 255.0
        crop, _ = unpack_views(x)
        sens = m.sensor(crop)
        s = sens["embedding"] if m.conditioning == "sensor" else m.const.float()[192:].expand(x.shape[0], -1)
        dg, db = m.gen(s)
        dgs.append(dg.half().cpu()); dbs.append(db.half().cpu()); ps.append(torch.sigmoid(sens["presence_logit"]).cpu().numpy())
    return torch.cat(dgs).float(), torch.cat(dbs).float(), np.concatenate(ps)


def group_stats(dg: torch.Tensor, db: torch.Tensor, g_m: torch.Tensor, b_m: torch.Tensor, g_pub: torch.Tensor, b_pub: torch.Tensor) -> dict[str, Any]:
    """Per LN group: mean over frames of the per-layer ratios, then mean over the group's layers."""
    out = {}
    ng, nb = g_m.norm(dim=1), b_m.norm(dim=1)  # (L,)
    npg, npb = g_pub.norm(dim=1), b_pub.norm(dim=1)
    rel_dg = (dg.norm(dim=2) / ng).mean(0)  # (L,)
    rel_db = (db.norm(dim=2) / nb).mean(0)
    spread_g = ((dg - dg.mean(0, keepdim=True)).norm(dim=2) / ng).mean(0)
    spread_b = ((db - db.mean(0, keepdim=True)).norm(dim=2) / nb).mean(0)
    eff_g = ((g_m + dg - g_pub).norm(dim=2) / npg).mean(0)
    eff_b = ((b_m + db - b_pub).norm(dim=2) / npb).mean(0)
    for name, idx in GROUPS.items():
        out[name] = {k: float(v[idx].mean()) for k, v in (("rel_dgamma", rel_dg), ("rel_dbeta", rel_db), ("spread_dgamma", spread_g),
                                                         ("spread_dbeta", spread_b), ("eff_dist_gamma", eff_g), ("eff_dist_beta", eff_b))}
    out["all"] = {k: float(np.mean([out[g][k] for g in GROUPS])) for k in out["pre"]}
    return out


def static_dist(g: torch.Tensor, b: torch.Tensor, g_pub: torch.Tensor, b_pub: torch.Tensor) -> dict[str, dict[str, float]]:
    eg, eb = (g - g_pub).norm(dim=1) / g_pub.norm(dim=1), (b - b_pub).norm(dim=1) / b_pub.norm(dim=1)
    out = {name: {"eff_dist_gamma": float(eg[idx].mean()), "eff_dist_beta": float(eb[idx].mean())} for name, idx in GROUPS.items()}
    out["all"] = {k: float(np.mean([out[g][k] for g in GROUPS])) for k in out["pre"]}
    return out


def corr_dfd() -> dict[str, Any]:
    from scipy.stats import pearsonr, spearmanr

    d = RESULTS_ROOT / "dfd" / "scores"
    load_s = lambda r: np.load(d / f"{r}__clean.npz")  # noqa: E731
    pub = load_s("gend_public")
    out = {}
    for r in ("gend_aug", "lumen2_uncond", "lumen2"):
        z = load_s(r)
        assert np.array_equal(z["frame_key"], pub["frame_key"])
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))  # noqa: E731
        a, b = lg(pub["frame_prob"]), lg(z["frame_prob"])
        out[r] = {"pearson_logit": float(pearsonr(a, b)[0]), "spearman_prob": float(spearmanr(pub["frame_prob"], z["frame_prob"])[0]),
                  "mean_abs_prob_diff": float(np.abs(pub["frame_prob"] - z["frame_prob"]).mean()), "n_frames": int(len(a))}
    return out


def sensor_clean() -> dict[str, Any]:
    out = {}
    for lab, f in (("FF++ clean", RESULTS_ROOT / "lumen2/lumen2/sensor/lumen2__clean.npz"), ("DFD clean", RESULTS_ROOT / "dfd/sensor/lumen2__clean.npz"),
                   ("FF++ c40", RESULTS_ROOT / "lumen2/lumen2/sensor/lumen2__c40.npz")):
        p = np.load(f)["presence"]
        out[lab] = {"mean_presence": [float(v) for v in p.mean(0)], "flag_rate": [float(v) for v in (p > 0.5).mean(0)],
                    "any_flag": float((p > 0.5).any(1).mean()), "n_frames": int(len(p))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dcfg.lumen2.clean_ln_check", description=__doc__.split("\n")[0])
    ap.add_argument("--per-video", type=int, default=4)
    ap.add_argument("--out", default=str(RESULTS_ROOT / "lumen2" / "clean_ln_check.md"))
    a = ap.parse_args(argv)
    from dcfg.gend.evaluate_gend import CropSource

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pub = load(None)
    g_pub, b_pub = ln_params(pub)
    g_aug, b_aug = gend_aug_ln(pub)
    del pub
    l2 = load(W / "lumen2_best_trainable.pt")
    g_l2, b_l2 = ln_params(l2)
    un = load(W / "lumen2_uncond_best_trainable.pt", "constant")
    g_un, b_un = ln_params(un)
    for m in (l2, un):
        m.base = None  # keep only sensor + generator (+ const) on the GPU
        m.cond_lns = []
        m.to(dev)
    allc = load_conditions(CONDITIONS_YAML)
    ff = SubsetSource(CropSource(DATA_ROOT / "gend_crops"), a.per_video)
    dr = DATA_ROOT / "gend_crops_dfd"
    dfd = SubsetSource(CropSource(dr, json_path=str(dr / "DFD.json"), frames_root=dr), a.per_video)
    sets = [("FF++ " + c, ff, allc[c]) for c in CONDS] + [("DFD clean", dfd, allc["clean"]), ("DFD mixed_heavy", dfd, allc["mixed_heavy"])]
    res: dict[str, Any] = {"static": {"GenD-aug": static_dist(g_aug, b_aug, g_pub, b_pub), "LUMEN2 shared LN only": static_dist(g_l2, b_l2, g_pub, b_pub),
                                      "uncond shared LN only": static_dist(g_un, b_un, g_pub, b_pub)}, "per_set": {}}
    for lab, src, cond in sets:
        dg, db, p = modulation(l2, src, cond, dev)
        dgu, dbu, _ = modulation(un, src, cond, dev)
        res["per_set"][lab] = {"n_frames": int(len(dg)), "LUMEN2": group_stats(dg, db, g_l2, b_l2, g_pub, b_pub),
                               "uncond": group_stats(dgu, dbu, g_un, b_un, g_pub, b_pub), "presence_mean": [float(v) for v in p.mean(0)],
                               "dgamma_mean": dg.mean(0)}  # kept for the clean-vs-clean comparison below, dropped before saving
        print(f"{lab}: {len(dg)} frames", flush=True)
    # does the per-image modulation differ between FF++ clean and DFD clean beyond the within-set spread?
    a_, b_ = res["per_set"]["FF++ clean"]["dgamma_mean"], res["per_set"]["DFD clean"]["dgamma_mean"]
    res["ff_vs_dfd_clean_mean_dgamma_gap_rel"] = float(((a_ - b_).norm(dim=1) / g_l2.norm(dim=1)).mean())
    for v in res["per_set"].values():
        v.pop("dgamma_mean")
    res["sensor_clean"] = sensor_clean()
    res["dfd_clean_corr_with_public_gend"] = corr_dfd()
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    out.write_text(render(res, a.per_video))
    print(out)
    return 0


def render(r: dict[str, Any], per_video: int) -> str:
    L = ["# Clean-image LayerNorm check (exploratory, never used as a claim)", "",
         f"Sensor + LN generator outputs on {per_video} linspace frames per test video (FF++ test videos and all DFD videos; frame counts per set below); "
         "LayerNorm parameters from results/weights. Ratios are per LayerNorm (L2 norm over the 1024 channels), averaged over frames, then over the "
         "layers of a group (50 LayerNorms: pre, 2 per block x 24, post). `rel` = ||dgamma|| / ||gamma_model||; `spread` = between-image part "
         "||dgamma_i - mean_i dgamma|| / ||gamma_model||; `eff dist` = ||(gamma_model + dgamma_i) - gamma_publicGenD|| / ||gamma_publicGenD|| (beta likewise).", ""]
    L += ["## 1. Size of LUMEN2's per-image modulation (all 50 LNs averaged)", "",
          "| set | frames | rel dgamma | rel dbeta | spread dgamma | spread dbeta | uncond rel dgamma | uncond rel dbeta |", "|---|---|---|---|---|---|---|---|"]
    for lab, v in r["per_set"].items():
        a, u = v["LUMEN2"]["all"], v["uncond"]["all"]
        L.append(f"| {lab} | {v['n_frames']} | {a['rel_dgamma']:.4f} | {a['rel_dbeta']:.4f} | {a['spread_dgamma']:.4f} | {a['spread_dbeta']:.4f} | {u['rel_dgamma']:.4f} | {u['rel_dbeta']:.4f} |")
    L += ["", f"Gap between the MEAN modulation on FF++ clean and on DFD clean (relative to ||gamma||, averaged over LNs): {r['ff_vs_dfd_clean_mean_dgamma_gap_rel']:.4f}.", ""]
    L += ["## 2. Effective LayerNorm distance from public GenD (all 50 LNs averaged)", "",
          "| model | set | eff dist gamma | eff dist beta |", "|---|---|---|---|"]
    for m, v in r["static"].items():
        L.append(f"| {m} | (image-independent) | {v['all']['eff_dist_gamma']:.4f} | {v['all']['eff_dist_beta']:.4f} |")
    for lab, v in r["per_set"].items():
        for m in ("uncond", "LUMEN2"):
            L.append(f"| {m} (incl. modulation) | {lab} | {v[m]['all']['eff_dist_gamma']:.4f} | {v[m]['all']['eff_dist_beta']:.4f} |")
    L += ["", "### By layer group (gamma eff dist: GenD-aug / uncond / LUMEN2, FF++ clean and DFD clean)", "",
          "| group | GenD-aug | uncond FF++ clean | LUMEN2 FF++ clean | uncond DFD clean | LUMEN2 DFD clean | LUMEN2 rel dgamma DFD clean |", "|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        f_, d_ = r["per_set"]["FF++ clean"], r["per_set"]["DFD clean"]
        L.append(f"| {g} | {r['static']['GenD-aug'][g]['eff_dist_gamma']:.4f} | {f_['uncond'][g]['eff_dist_gamma']:.4f} | {f_['LUMEN2'][g]['eff_dist_gamma']:.4f} | "
                 f"{d_['uncond'][g]['eff_dist_gamma']:.4f} | {d_['LUMEN2'][g]['eff_dist_gamma']:.4f} | {d_['LUMEN2'][g]['rel_dgamma']:.4f} |")
    L += ["", "## 3. LUMEN2 sensor presence on clean (full evaluation outputs; ops jpeg, blur, noise, resize)", "",
          "| set | frames | mean presence prob | flag rate (p > 0.5) | any op flagged |", "|---|---|---|---|---|"]
    for lab, v in r["sensor_clean"].items():
        L.append(f"| {lab} | {v['n_frames']} | {', '.join(f'{x:.3f}' for x in v['mean_presence'])} | {', '.join(f'{x:.3f}' for x in v['flag_rate'])} | {v['any_flag']:.3f} |")
    L += ["", "## 4. DFD clean: agreement with public GenD (all frames)", "", "| model | Pearson (logit) | Spearman (prob) | mean abs prob diff |", "|---|---|---|---|"]
    for m, v in r["dfd_clean_corr_with_public_gend"].items():
        L.append(f"| {m} | {v['pearson_logit']:.4f} | {v['spearman_prob']:.4f} | {v['mean_abs_prob_diff']:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
