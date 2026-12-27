# Evidence

Measurements from the runs behind `DEVIATIONS.md`, copied off the vast.ai instances before they
were destroyed. These are the only surviving copies: the instance storage, the caches and the
pilot checkpoint are gone (D6).

**Every number here is on the dev set or is a hardware benchmark. `source_6` is locked and no
held-out number has been computed.**

| Folder | What it holds |
|---|---|
| `g0/` | G0 data gate: S3 throughput, cache-build rate, loader rate, manifest build log, the illumination-header scan behind D3, and the pre-GPU synthetic-tile step benchmark. |
| `baselines_dev/` | Dev metrics for ImageNet-frozen DINO and random init, on the dev cache (4 DMSO wells per plate). |
| `cellprofiler_dev/` | CellProfiler scored on exactly the dev-cache wells (`--restrict-to-dev-cache`), the G2 comparison input. |
| `g1_pilot_seed0/` | The G1 pilot: gate report, per-step training log, per-epoch dev log, GPU utilisation, the resolved config, and the gated run script's own log. |

## The headline numbers

G0 (second host, Amsterdam; the first host failed and was replaced, D1):

| Measurement | Value | Gate |
|---|---|---|
| S3 read, 1 process x 64 threads | 100.2 MB/s over 609 s | >=150, switch below 100 (overridden, D2) |
| S3 read, 69 processes x 1 thread | 495 MB/s, 0 errors | - |
| Cache build | 49.9 sites/s | >=40 |
| Loader, 10 workers | 633.4 samples/s | >=400 |

Training cache: 350,975 tiles from 178,467 sites, zstd ratio 0.562, 186 GB, built in 5,647 s.
Dev cache: 13,386 samples, 29 shards, zstd ratio 0.524, 27 GB.

Dev cross-source mAP (the G1(c) and G2 metric):

| Encoder | dev cross-source mAP |
|---|---|
| Random init | 0.0336 |
| **Ours, step 9590 (epoch 7)** | **0.0568** |
| ImageNet-frozen DINO | 0.1010 |
| CellProfiler | 0.1480 |

G1 verdict: **FAIL** on criterion (c) - 0.0568 against a threshold of 0.1110. Criteria (a) and (b)
passed. See `g1_pilot_seed0/g1_report.txt` and D5.

## Reading the position probe

The `position_probe` numbers in `baselines_dev/` and `cellprofiler_dev/` were written **before**
the D4 fix, so their `chance_col` field reads `0.0417` (1/24, the plate format). That is wrong for
these wells. On the 176 anchor plates the DMSO wells of sources 2, 3 and 8 occupy **only columns 2
and 23**, so column is a binary problem and **the correct chance level is 0.5**. The measured
accuracies are unaffected; only the baseline they are read against moves. Read as:

| Encoder | `bal_acc_col` | vs chance 0.5 |
|---|---|---|
| Random init | 0.659 | mild |
| ImageNet-frozen | 0.560 | almost none |
| Ours, step 9590 | 0.673 | mild |

`chance_row` (1/16) was already correct. `edge_auc` is driven entirely by the row edge for these
wells, because columns 2 and 23 are not the plate edge.
