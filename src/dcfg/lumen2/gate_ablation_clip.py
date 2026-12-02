"""CLIP gate ablation report -> results/lumen2/gate_ablation_clip.md (+ .json, + gate_ablation_clip_line.txt for the phone).

    python -m dcfg.lumen2.gate_ablation_clip [--n-boot 1000]

Applies the rule pre-registered in docs/DECISIONS.md (2026-12-02) AS WRITTEN: paired LUMEN2 - lumen2_nogate, 95% video-level bootstrap
CI (one shared resample matrix over GenD-aug, nogate, LUMEN2) on every pre-declared metric. The gate is claimed only if the CI is entirely
> 0 on at least one of synthetic-degraded mean, heavy-damage mean, video AUC synthetic mean, AND no safety loss (clean c23, clean DFD:
CI not entirely < 0). Otherwise nogate becomes the main method (the cheaper design wins a tie).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dcfg.lumen2 import analysis as A
from dcfg.lumen2.report import R, Study, check_same_frames, dfd_metrics, f4, load_json, paired_metrics
from dcfg.lumen2.uncond_report import outcomes
from dcfg.paths import RUNS_ROOT

AUG, NG, NEW = "GenD-aug", "LUMEN2-nogate", "LUMEN2"
KEY = ["synth_mean", "heavy_mean", "video_synth_mean"]
SAFETY = ["clean", "dfd_clean"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dcfg.lumen2.gate_ablation_clip", description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=str(R / "gate_ablation_clip.md"))
    a = ap.parse_args(argv)
    dirs = {AUG: ("gend_aug", R / "gend_aug"), NG: ("lumen2_nogate", R / "lumen2_nogate"), NEW: ("lumen2", R / "lumen2")}
    st = Study(dirs, A.ALL_CONDS, a.n_boot)
    check_same_frames(None, None, A.ALL_CONDS, dirs[NG][1], dirs[NEW][1], "lumen2_nogate", "lumen2")
    runs = {AUG: "gend_aug", NG: "lumen2_nogate", NEW: "lumen2"}
    res, res_n = paired_metrics(st, NG, NEW, a.n_boot), paired_metrics(st, AUG, NG, a.n_boot)
    dfd, dfd_n = dfd_metrics(NG, NEW, runs, a.n_boot), dfd_metrics(AUG, NG, runs, a.n_boot)
    out, out_n = outcomes(res, dfd), outcomes(res_n, dfd_n)
    key_wins = [k for k in KEY if out[k] == "win"]
    safety_ok = all(out[k] == "ok" for k in SAFETY)
    pending = [k for k in SAFETY + KEY if out[k] == "pending"]
    claimed = bool(key_wins) and safety_ok and not pending
    train = load_json(RUNS_ROOT / "lumen2_nogate_train/done.json") or {}

    L = ["# CLIP gate ablation: LUMEN2 minus LUMEN2-nogate (pre-registered rule)", "",
         "LUMEN2-nogate = LUMEN2 without the DCT gate (definition and rule: docs/DECISIONS.md 2026-12-02, registered before training). Frame AUC "
         "unless stated, FF++ c23 test + c40 and DFD, identical frames/degradations for all models. Paired differences with 95% video-level "
         f"bootstrap CI ({a.n_boot} resamples, one shared resample matrix). Win = CI entirely on the favourable side of 0 (ECE: lower is better).", ""]
    if train:
        L += [f"Training: stop reason **{train.get('stop_reason')}**, best epoch {train.get('best_epoch')} of {train.get('epochs_run')} (1-based), "
              f"val mean AUC {train.get('best_val_mean_auc', float('nan')):.4f} (LUMEN2: epoch 6, 0.9305); LUMEN parts "
              f"{train.get('part_params', {}).get('LUMEN parts total')}.", ""]
    L += ["## Rule applied as written", ""]
    for k in KEY:
        L.append(f"- {A.METRICS[k][0]}: LUMEN2 - nogate {f4(res[k]['diff'], True)} -> {out[k]}")
    for k in SAFETY:
        src = dfd if k.startswith("dfd") else res
        L.append(f"- Safety, {A.METRICS[k][0]}: {f4(src[k]['diff'], True) if src else 'n/a'} -> {out[k]}")
    verdict = ("**The gate is CLAIMED** (wins on " + ", ".join(key_wins) + ", no safety loss)." if claimed else
               f"**The gate is NOT claimed; nogate becomes the main method** ({'pending: ' + ', '.join(pending) if pending else ('no win on the three key metrics' if not key_wins else 'safety loss')}).")
    L += ["", f"Verdict: {verdict}", "", "## Every pre-declared metric", ""]
    rows = []
    for k, (label, role, _) in A.METRICS.items():
        s, sn = (dfd, dfd_n) if k.startswith("dfd") else (res, res_n)
        if not s or k not in s:
            rows.append([label, role, "n/a", "n/a", "n/a", "n/a", "pending", "n/a"]); continue
        rows.append([label, role, f4(sn[k]["base"]), f4(s[k]["base"]), f4(s[k]["new"]), f4(s[k]["diff"], True), out[k], f"{f4(sn[k]['diff'], True)} ({out_n[k]})"])
    L += st.gf.md_table(["metric", "role", AUG, NG, NEW, f"{NEW} - {NG}", "outcome", f"{NG} - {AUG} (context)"], rows)
    o = Path(a.out)
    o.write_text("\n".join(L) + "\n")
    o.with_suffix(".json").write_text(json.dumps({"lumen2_minus_nogate": res, "nogate_minus_gend_aug": res_n, "dfd": dfd, "dfd_nogate_vs_aug": dfd_n,
                                                  "outcomes": out, "gate_claimed": claimed, "key_wins": key_wins, "safety_ok": safety_ok}, indent=2, default=float))
    d = lambda k: f"{res[k]['diff'][0]:+.4f} [{res[k]['diff'][1]:+.4f},{res[k]['diff'][2]:+.4f}]"  # noqa: E731
    line = (f"Gate ablation (LUMEN2-nogate): synth {d('synth_mean')}, heavy {d('heavy_mean')}, video {d('video_synth_mean')}; "
            + ("GATE CLAIMED" if claimed else "gate NOT claimed -> nogate is main method"))
    (R / "gate_ablation_clip_line.txt").write_text(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
