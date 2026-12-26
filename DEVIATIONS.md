# DEVIATIONS from PREREG.md (tag `prereg-v1`)

Each entry gives the date, the change, the reason, and whether any result (dev or held-out) had been seen when it was made.

## D1. Compute: A100 80 GB PCIe instead of A100 SXM4 80 GB (2026-12-26)

- **Registered (PREREG §5.8):** one on-demand vast.ai A100 SXM4 80 GB instance for every stage.
- **Used:** one vast.ai A100 80 GB **PCIe** instance (300 W power limit) in Amsterdam, NL.
  Software: Python 3.12.3 and torch 2.10.0+cu128, on the host's Ubuntu image instead of the `pytorch/pytorch:2.7.0` image of RUNBOOK §1.
- **Reason:** availability and price. A first host (A800 80 GB PCIe, Boise, US) failed G0 with 69 MB/s from S3 over 604 s, so the host was switched, as PREREG §5.8 prescribes.
- **Effect on the science:** none intended. The configs, run hash, batch size, precision and schedule are unchanged. GPU kernels may differ numerically between cards.
- **Results seen when made:** none, dev or held-out. Only hardware benchmarks had been run: S3 speed, cache-build rate, and training throughput on synthetic random tiles.

## D2. G0 S3 gate overridden (2026-12-26)

- **Registered (PREREG §5.7, DESIGN §5.4):** at least 150 MB/s sustained from S3 over 10 minutes; under 100 MB/s, switch hosts.
- **Measured on the Amsterdam host:** 100.2 MB/s over 609 s with `bench_io.py s3` (1 process, 64 threads). This misses the 150 MB/s target but is not under 100. The cache-build rate passed: 49.9 sites/s (target 40), downloads included.
- **Reason for going ahead:** the benchmark's single Python process was the limit, not the network. In back-to-back runs on random training files, 1 process × 64 threads reached 86 MB/s (15 s) and 69 processes × 1 thread reached 495 MB/s (45 s, no errors). The cache build uses 69 processes. The multi-process rate was not measured over the full 10 minutes.
- **Effect on the science:** none. It affects only download time.
- **Results seen when made:** none, dev or held-out.

## D3. `load_illum` accepts integer illumination dtypes (2026-12-26)

- **Registered (DESIGN §1.1):** read the dtype and shape from the `.npy` header, never assume them. DESIGN inferred float16 for source_7 from its file size of 2,764,928 B. `load_illum` enforced a float dtype.
- **Found:** all 550 source_7 illumination files (110 plates × 5 channels) are **uint16 at 1080×1280**, matching the image shape. `compute_plate_norms` raised `illumination function has non-float dtype uint16` and stopped the cache build. Every other source is float32 at native size, as registered:

  | source | dtype | shape | files |
  |---|---|---|---|
  | 2 | float32 | 996² | 340 |
  | 3 | float32 | 1080² | 335 |
  | 6 | float32 | 970² | 260 |
  | 7 | **uint16** | 1080×1280 | 550 |
  | 8 | float32 | 1024² | 285 |
  | 10 | float32 | 1000² | 190 |

  Header scan: `results/g0_illum_scan.txt`. This is the G0 "illum dtypes read" item of DESIGN §5.4.
- **Change:** `load_illum` accepts any numeric dtype (`kind in "fiu"`) and casts to float32. The 2-D, positive, finite and shape checks are unchanged, as is `allow_pickle=False`. A non-numeric dtype still raises.
- **Why this is safe:** an integer field is a float field times a constant, and a constant scale on illum cancels **exactly** in the per-plate affine map (DESIGN §1.1 step 2), because the lo/hi percentiles are measured on the same illumination-corrected sites of the same plate. Checked two ways before the cache build:
  - on 8 real source_7 sites of plate CP1-SC1-01, with illum scaled by 1, 1,000 and 65,535: the lo/hi percentiles scaled by exactly the same factor and the uint8 tiles were identical up to ±1 of float rounding;
  - `tests/test_tiff_illum.py::test_illum_constant_scale_cancels_in_plate_affine`.

  The same affine cancellation holds for the per-image-norm ablation and for the per-crop and per-image baseline adapters.
- **Scope:** source_7 is eval-only (`data.excluded_sources`), so no training or dev tile is affected: all 110 plates have `train=0, dev=0`. It supplies the M5 cross-dose queries (E2), a Holm family member (PREREG §1), so the alternative, dropping source_7, would have dropped a registered secondary.
- **Also observed, for reading M5:** the 550 source_7 illumination files have only **4 distinct contents** (SHA-256 of the bytes). They are byte-identical across every plate within a (batch, channel) group, all 40 groups hold a single distinct file, the same contents repeat across all 8 batches, and the RNA and AGP files are byte-identical to each other. The maximum is exactly 65,535 in every file, so the field looks clipped at the top of the uint16 range. None of this changes the cached pixels, by the cancellation above, but source_7 therefore receives one fixed illumination field rather than a per-plate one, which bears on M5's interpretation. Not investigated further, because M5 is exploratory (DESIGN §4.3).
- **Results seen when made:** none, dev or held-out.

## Note on the plate normalisation driver (2026-12-26, not a deviation)

`data/plate_norm.json` was computed by a parallel driver (`scripts/par_plate_norm.py`) that calls the registered `compute_plate_norms` once per plate, instead of the serial loop inside `write_shards.py`. The function, its arguments and the manifest are unchanged, and plates are independent by construction. The run checks every plate it computes against the serial values for the plates the serial loop had already written, and stops if any differ. This affects wall-clock time only.
