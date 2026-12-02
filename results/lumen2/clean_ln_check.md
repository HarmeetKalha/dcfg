# Clean-image LayerNorm check (exploratory, never used as a claim)

Sensor + LN generator outputs on 4 linspace frames per test video (FF++ test videos and all DFD videos; frame counts per set below); LayerNorm parameters from results/weights. Ratios are per LayerNorm (L2 norm over the 1024 channels), averaged over frames, then over the layers of a group (50 LayerNorms: pre, 2 per block x 24, post). `rel` = ||dgamma|| / ||gamma_model||; `spread` = between-image part ||dgamma_i - mean_i dgamma|| / ||gamma_model||; `eff dist` = ||(gamma_model + dgamma_i) - gamma_publicGenD|| / ||gamma_publicGenD|| (beta likewise).

## 1. Size of LUMEN2's per-image modulation (all 50 LNs averaged)

| set | frames | rel dgamma | rel dbeta | spread dgamma | spread dbeta | uncond rel dgamma | uncond rel dbeta |
|---|---|---|---|---|---|---|---|
| FF++ clean | 2800 | 0.0974 | 0.3382 | 0.0085 | 0.0324 | 0.1285 | 0.4629 |
| FF++ jpeg_q10 | 2800 | 0.1374 | 0.4982 | 0.0077 | 0.0298 | 0.1285 | 0.4629 |
| FF++ blur_s4 | 2800 | 0.1183 | 0.4324 | 0.0034 | 0.0132 | 0.1285 | 0.4629 |
| FF++ noise_s20 | 2800 | 0.1284 | 0.4698 | 0.0080 | 0.0312 | 0.1285 | 0.4629 |
| FF++ resize_0.25 | 2800 | 0.1109 | 0.3888 | 0.0072 | 0.0279 | 0.1285 | 0.4629 |
| FF++ mixed_heavy | 2800 | 0.1376 | 0.5028 | 0.0048 | 0.0181 | 0.1285 | 0.4629 |
| FF++ c40 | 2800 | 0.1008 | 0.3508 | 0.0092 | 0.0354 | 0.1285 | 0.4629 |
| DFD clean | 13724 | 0.0951 | 0.3310 | 0.0112 | 0.0431 | 0.1285 | 0.4629 |
| DFD mixed_heavy | 13724 | 0.1366 | 0.4997 | 0.0058 | 0.0219 | 0.1285 | 0.4629 |

Gap between the MEAN modulation on FF++ clean and on DFD clean (relative to ||gamma||, averaged over LNs): 0.0028.

## 2. Effective LayerNorm distance from public GenD (all 50 LNs averaged)

| model | set | eff dist gamma | eff dist beta |
|---|---|---|---|
| GenD-aug | (image-independent) | 0.0752 | 0.3158 |
| LUMEN2 shared LN only | (image-independent) | 0.0283 | 0.1019 |
| uncond shared LN only | (image-independent) | 0.0282 | 0.1031 |
| uncond (incl. modulation) | FF++ clean | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ clean | 0.1239 | 0.4345 |
| uncond (incl. modulation) | FF++ jpeg_q10 | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ jpeg_q10 | 0.1652 | 0.6000 |
| uncond (incl. modulation) | FF++ blur_s4 | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ blur_s4 | 0.1456 | 0.5315 |
| uncond (incl. modulation) | FF++ noise_s20 | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ noise_s20 | 0.1561 | 0.5708 |
| uncond (incl. modulation) | FF++ resize_0.25 | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ resize_0.25 | 0.1382 | 0.4890 |
| uncond (incl. modulation) | FF++ mixed_heavy | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ mixed_heavy | 0.1653 | 0.6040 |
| uncond (incl. modulation) | FF++ c40 | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | FF++ c40 | 0.1275 | 0.4482 |
| uncond (incl. modulation) | DFD clean | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | DFD clean | 0.1216 | 0.4272 |
| uncond (incl. modulation) | DFD mixed_heavy | 0.1565 | 0.5673 |
| LUMEN2 (incl. modulation) | DFD mixed_heavy | 0.1643 | 0.6008 |

### By layer group (gamma eff dist: GenD-aug / uncond / LUMEN2, FF++ clean and DFD clean)

| group | GenD-aug | uncond FF++ clean | LUMEN2 FF++ clean | uncond DFD clean | LUMEN2 DFD clean | LUMEN2 rel dgamma DFD clean |
|---|---|---|---|---|---|---|
| pre | 0.0621 | 0.1284 | 0.1070 | 0.1284 | 0.1047 | 0.0838 |
| blocks 0-7 | 0.0695 | 0.1601 | 0.1220 | 0.1601 | 0.1199 | 0.0923 |
| blocks 8-15 | 0.0724 | 0.1538 | 0.1159 | 0.1538 | 0.1139 | 0.0871 |
| blocks 16-23 | 0.0510 | 0.1213 | 0.0894 | 0.1213 | 0.0879 | 0.0671 |
| post | 0.1209 | 0.2191 | 0.1849 | 0.2191 | 0.1813 | 0.1450 |

## 3. LUMEN2 sensor presence on clean (full evaluation outputs; ops jpeg, blur, noise, resize)

| set | frames | mean presence prob | flag rate (p > 0.5) | any op flagged |
|---|---|---|---|---|
| FF++ clean | 22388 | 0.016, 0.035, 0.003, 0.034 | 0.006, 0.007, 0.000, 0.007 | 0.016 |
| DFD clean | 109449 | 0.098, 0.025, 0.010, 0.020 | 0.075, 0.017, 0.006, 0.014 | 0.088 |
| FF++ c40 | 22340 | 0.015, 0.051, 0.009, 0.046 | 0.004, 0.020, 0.001, 0.015 | 0.032 |

## 4. DFD clean: agreement with public GenD (all frames)

| model | Pearson (logit) | Spearman (prob) | mean abs prob diff |
|---|---|---|---|
| gend_aug | 0.8811 | 0.8803 | 0.1533 |
| lumen2_uncond | 0.8356 | 0.8306 | 0.1773 |
| lumen2 | 0.8817 | 0.8413 | 0.1222 |
