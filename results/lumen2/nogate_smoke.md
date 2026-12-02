# LUMEN2 smoke test

Verdict: **PASS**

| check | result |
|---|---|
| step-0 LUMEN2 == GenD | max |logit diff| 1.08e-05, max |embedding diff| 1.88e-06, w all 1: True -> ok |
| damaged-image stream == GenD-aug | 224 view and 256 view hashes equal in 2 slices; 25830 record-order hashes vs runs/gendaug_train/batches.log, 0 mismatches -> ok |
| 300 optimiser steps (1200 micro-steps) | main loss -1.3480 -> -1.4373, sensor loss 0.7783 -> 0.7267 (first -> last quarter), NaN steps 0, U/V abs sums 403/407 -> ok |
| resume | resumed True, batch hashes equal True, max |param diff| 3.63e-04, BN buffers (max relative diff) 1.01e-02 -> ok |
| time | 37.0 img/s -> epoch train 82.7 min + val 6.4 min; 18 epochs = **26.7 h** (limit 30 h); peak GPU 8417 MB |

## Parameters per part

| part | params |
|---|---|
| gend_trainable (LayerNorms + head, = GenD-aug) | 104,450 |
| sensor | 772,264 |
| gate (MLP + 2 LN) | 0 |
| ln_generator (MLP + U,V) | 837,000 |
| LUMEN parts total | 1,609,264 |
