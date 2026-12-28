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

## D4. Position probe: chance level computed from the labels present (2026-12-27)

- **Registered (DESIGN §4.4):** the well-position probe predicts row (16 classes) and column (24) and reports balanced accuracy "vs chance".
- **Found:** `position_probe` hardcoded `chance_row = 1/16` and `chance_col = 1/24`, the plate format, while balanced accuracy averages recall over the labels **actually present** in the evaluated wells. On the 176 anchor plates that carry the dev cache, the DMSO wells of sources 2, 3 and 8 occupy **only columns 2 and 23**, split almost exactly 50/50 (source_2 1024/1022, source_3 944/944, source_8 848/848; every plate has exactly 2 distinct columns). Checked on `data/anchor/anchor_wells_high.parquet`. Column is therefore a **binary** problem with chance **0.5**, and the reported 0.0417 understated it by 12x. Rows span all 16 values, so `chance_row` was already correct.
- **Change:** `chance_row`/`chance_col` are now `1 / (number of distinct labels present)`, with `n_row_labels`, `n_col_labels` and `plate_format` added to the output so the null is explicit. `n_rows`/`n_cols` still define the plate format and are used only for the edge flag. Test: `tests/test_probes.py::test_chance_is_set_by_the_labels_present_not_the_plate_format`.
- **Effect on the science:** reported diagnostics only. No gate reads these fields: the G2 criterion compares `bal_acc_row` to CellProfiler's as a ratio (`<= 1.5x`), which the constant does not enter, and no other code in `src/` or `scripts/` reads `chance_row`/`chance_col`. The run hash is unchanged. Measured accuracies are unchanged; only the baseline they are read against moves.
- **How it changes the reading of G1:** against the correct null the column probe is mild for every encoder, not the strong shortcut it appeared to be: random init 0.659, ImageNet-frozen 0.560, ours at step 9590 0.673, all against chance 0.5. Columns 2 and 23 are the outermost DMSO columns, so a weak left/right edge signal is expected. This removes the column probe as **evidence** for shortcut learning (risk R3); it does not rule R3 out. No plate or source probe was ever run on our embeddings, and the training loss fell from 11.19 to 5.66 by step 1950 while dev mAP still sat at random-init level, which is unexplained.
- **Results seen when made:** yes - the G1 pilot dev metrics and the ImageNet-frozen and random-init dev baselines, all on the dev set. source_6 remains locked. The bug was found while diagnosing the G1(c) failure, and the correction was derived from the platemap, not from any metric.

## D5. G1(c) failed; the pilot's endpoint moved to the end of the LR warmup (2026-12-27)

- **Registered (DESIGN §5.4, PREREG §5.6):** the G1 pilot is the first **2 h** of seed 0. Criterion (c): dev cross-source mAP >= ImageNet-frozen + 0.01. On (b) or (c) failing: "stop, inspect augmentations and normalisation, and re-pilot once".
- **Measured (2026-12-26, `results/g1_report.txt`):** (a) and (b) passed - 493.5 samples/s in-step, data wait 0.1%, GPU busy 93%, teacher entropy 4.11 of a maximum 11.09, feature std 0.75x initial. **(c) failed: 0.0568 vs a threshold of 0.1110** (ImageNet-frozen 0.1010 + 0.01). The gated run script stopped and did not start the main run.
- **Inspection done, as the gate prescribes.** Read of the trajectory and the schedule:
  - Dev cross-source mAP rose at **every** eval, with the largest step last: 0.0351, 0.0368, 0.0391, 0.0381, 0.0466, 0.0507, 0.0568. Random init scores 0.0336, so about a third of the gap to ImageNet-frozen had been closed.
  - No collapse on any registered indicator; training loss fell 11.19 -> 5.14.
  - Shortcut learning ruled out as the explanation by D4 above.
  - The pilot stopped at **step 9590 of 137,000, epoch 7 of 100**, inside the configured **10-epoch LR warmup** (`run.warmup_epochs: 10.0`), so it never reached peak learning rate; the teacher-temperature schedule (`warmup_teacher_temp_epochs: 30.0`) was 7/30 complete.

  Inspection of normalisation, as the gate names it (2026-12-27, code read plus the accumulation scale, no GPU):
  - **Train/eval normalisation parity holds.** Training crops are `tiles_u8.float() / 255.0` then channel z-scored (`MultiCropAugment.__call__`, `.normalise`); `ViTEncoder` does `uint8 -> /255 -> channel z`; and `channel_mean`/`channel_std` are accumulated on `arr / 255.0` in `ShardWriter` (`shards.py:92`). All three are on the same 0-1 scale.
  - **The same statistics reach every encoder.** `channel_mean`/`channel_std` are not pinned in `configs/full.yaml`, so they come from the **training** cache's `stats.json` in all three paths: the trainer (`loop.py:123-126`), the dev hook (`trainer.channel_mean/std`) and `build_encoder` for the ImageNet and random baselines (`embed.py`, `load_stats(cfg.data.shards_dir)`). Ours and the baselines are therefore z-scored identically, and our checkpoint carries its own copy.
  - **The dev hook embeds with the EMA teacher backbone**, the same network and the same `eval.crop=224` / `eval.grid=4` the final evaluation uses. Training global crops are also 224, so crop size matches between training and evaluation.
  - **Not inspected when this entry was written:** the augmentation *content* - crop-scale jitter, blur and intensity-augmentation strength, and how many of the 6 local crops at 96 px are near-empty background. That needed tiles, and the caches were gone (D6), so it was batched into the next rental together with a plate probe and a source probe on our embeddings.
  - **Carried out 2026-12-27, after the re-pilot** (`scripts/inspect_augment.py`, `results/augment_inspection.json`; probes in `results/dev_imagenet.json`, `results/dev_random.json` and `runs/full_seed0/dev_log.csv`). **It found no defect**, so the premise of this entry's change - that something might be broken in the augmentation or normalisation path - is not supported. Global crops reach the ViT at per-channel mean within 0.084 of zero and std 0.989-1.024, local crops at mean within 0.114 and std 0.985-1.051. 11.13% of local crops carry under 10% foreground, against a median tile foreground of 0.097 in the cache log, so that is in line with the data rather than an anomaly. The source and plate probes are at their baselines on every epoch; see D8 for the full table and for the one diagnostic that is not, `same_well_gap`. **One caveat on reading the JSON:** `near_empty_threshold_pct: 10.0` is the cutoff that *defines* "near empty", not an alarm level it breached.
  - **Re-run on the training shards, 2026-12-28** (`results/augment_inspection_train.json`), because the first run read `data/shards/dev` rather than the cache the trainer actually augments. It is **cleaner than the dev run on every measure**: global crops at per-channel mean within 0.018 of zero and std 1.033-1.069, local crops at mean within 0.017 and std 1.033-1.077, and 6.84% of local crops under 10% foreground rather than 11.13%. The untouched tile statistics reproduce `channel_mean_used`/`channel_std_used` to three decimals, which is the expected result since those statistics are computed from this cache. The augmentation and normalisation path is therefore inspected on the right data and found sound; no outstanding inspection remains from the G1(c) response.
- **Change (mechanism):** `configs/pilot.yaml` stops at `run.stop_at_step: 13700` (a new non-science key counted on the absolute schedule) rather than `run.max_steps`, which counts only the steps of one process and would overshoot epoch 10 after a pre-emption, since `pod.sh train_loop` re-invokes with the same arguments. Test: `tests/test_resume.py::test_stop_at_step_is_absolute_across_a_resume`. The trainer runs the epoch-10 dev evaluation before the stop check in the same iteration, so `check_gates.py g1`, which reads the last dev row, reads epoch 10.
- **Change:** the pilot's endpoint becomes **the end of the LR warmup, epoch 10** (about 2.9 h at the measured wall-clock rate) instead of a wall-clock 2 h. **The criterion itself is unchanged**: dev cross-source mAP >= ImageNet-frozen + 0.01, i.e. >= 0.1110 against the same baseline file. (a) and (b) are unchanged. G2 at epoch 25 is unchanged and remains the first gate that compares against CellProfiler.
- **Reason:** criterion (c) exists to detect broken augmentations or normalisation before the main run is paid for (DESIGN §5.4). Every indicator of that failure mode passed, and the one criterion that failed was evaluated at a point where the optimiser had not finished warming up. Measuring it at the end of warmup tests the same intent at a defined point in the schedule rather than at a wall-clock time that depends on host throughput.
- **This is a gate change made with the result in hand, and is recorded as such.** The replacement endpoint and threshold were written here and committed **before** any new number existed. The 2 h result stands as reported above and is not revised or withdrawn: G1(c) **failed** at its registered endpoint.
- **Prediction, recorded before the re-pilot runs:** the re-pilot is expected to **fail** this criterion too. The last three dev gains average about +0.006/epoch; held at that rate, epoch 10 gives about **0.075**, against the 0.1110 threshold, so passing needs roughly **3x** the current rate of improvement. The endpoint is also the exact step at which the LR first reaches its peak (step 13,700), so the re-pilot gets no steps *at* peak LR - it measures the state on arrival at full LR, not after any training there. Both facts are recorded here so the re-sited gate cannot be read as one chosen to pass: it is a genuine test, and a second failure is the expected outcome on the current trajectory.
- **Spending:** this uses the single re-pilot the gate allows. The destroyed checkpoint (D6) means no training state was preserved by it.
- **Results seen when made:** yes - the full G1 pilot dev trajectory and the dev baselines, as listed above. source_6 remains locked and no held-out number has been computed.

## D6. Seed 0 restarts from scratch (2026-12-27)

- **Registered (PREREG §5.6):** "the G1 pilot runs the first 2 h of seed 0 (same run hash). The main run resumes its checkpoint."
- **What happened:** both vast.ai instances were destroyed on 2026-12-27 to stop idle billing after the gated run script halted at the G1 failure. Instance storage goes with the instance, so `runs/full_seed0/ckpt-step000009590.pt`, the 186 GB training cache, the 27 GB dev cache, `data/manifest.parquet` and `data/plate_norm.json` no longer exist. The metrics, logs, baselines, CellProfiler dev scoring and G0 evidence had been copied off and survive, under `results/` and `runs/g1_pilot_seed0/`.
- **Change:** seed 0 is trained from scratch on a rebuilt cache; the main run does not resume a pilot checkpoint.
- **Effect on the science:** the run hash, configs, seed and schedule are unchanged, and the cache build is seeded and deterministic given the manifest, so the rebuilt cache is expected to match. The manifest fix of commit `fc55ab2` (`drop_incomplete_sites`) is in the registered code, so a rebuild reproduces the corrected manifest without the manual surgery the first build needed. `scripts/pod.sh cache` now runs `scripts/manifest_fingerprint.py --expect-rows 178467` before building, and stops if the training-row count differs. The 2026-12-26 build also recorded a training-row hash of `d7cfabf20b06c64b`, computed ad hoc before that script existed and with its recipe unrecorded, so the rebuild is **not** expected to reproduce that string; the fingerprint script fixes a recipe from now on and the row count is the check that carries across the rebuild. What is lost is compute, not information.
- **Results seen when made:** yes - as in D5.

## D7. Sites with a missing channel URL are dropped; empty keys are refused at fetch, not at parse (2026-12-26, corrected 2026-12-27)

- **Registered (DESIGN §1.2, §4.1):** the manifest is built from each plate's `load_data.csv`, and every site carries one URL per stain. DESIGN assumed the index is complete.
- **Found (2026-12-26):** **one site in 291,746** has a blank `URL_OrigRNA` - source_3, batch CP60, plate `BR5876c3`, well K22, site 8. The blank URL became an empty object key, which addresses the **bucket root**; S3 answers that with an XML listing at HTTP 200, so it arrived at the TIFF decoder as image data and killed the dev cache build about 25 GB in with `TiffFileError: not a TIFF file: header=b'<?xm'`.
- **Change (commit `fc55ab2`):** `manifest.drop_incomplete_sites` removes any site missing a `key_<channel>`, called **after** all seeded selection so that no other row can shift; and `key_from_url` refuses an empty key.
- **Correction (2026-12-27):** refusing the empty key inside `key_from_url` was too early. `load_data.parse_load_data` calls it while parsing, so on a manifest built from scratch the one blank URL aborted the whole build (`ValueError: empty object key: ''`) before `drop_incomplete_sites` could drop the row. This did not surface on 2026-12-26 because that manifest had been built **before** the guard existed and was then repaired in place. It surfaced on the first rebuild after the caches were destroyed (D6). `key_from_url` now takes `allow_empty`, which only `parse_load_data` sets: a blank URL parses to an empty key, `drop_incomplete_sites` removes the site, and `Gallery.get` still validates with the strict default, so an empty key can never reach S3. Test: `tests/test_splits.py::test_parse_load_data_tolerates_a_blank_url_but_the_gallery_still_refuses_it`, which exercises parse-then-drop end to end rather than constructing a manifest directly, as the earlier test did.
- **Effect on the science:** one site of 291,746 is removed, and it is **not** a training site. On 2026-12-26 the hash of the sorted training rows was compared before and after the repair: `d7cfabf20b06c64b`, **178,467 rows, identical**. The run hash is unchanged.
- **Results seen when made:** none on 2026-12-26 - no dev or held-out metric existed. The 2026-12-27 correction was made with the G1 dev results seen (D5), but it changes only whether the manifest build completes, not which rows it yields.

## Note on the plate normalisation driver (2026-12-26, not a deviation)

`data/plate_norm.json` was computed by a parallel driver (`scripts/par_plate_norm.py`) that calls the registered `compute_plate_norms` once per plate, instead of the serial loop inside `write_shards.py`. The function, its arguments and the manifest are unchanged, and plates are independent by construction. The run checks every plate it computes against the serial values for the plates the serial loop had already written, and stops if any differ. This affects wall-clock time only.

## D8. Seed 0 continues past a failed G1 to the pre-registered G2 checkpoint (2026-12-28)

- **Registered (DESIGN §5.4):** if G1 criterion (b) or (c) fails, "stop, inspect augmentations and normalisation, and re-pilot once". That single re-pilot is D5, and it failed:

  | G1 criterion | Measured | Verdict |
  |---|---|---|
  | throughput >= 250 samples/s | 436.2 | PASS |
  | data wait < 10% | 0.08% | PASS |
  | GPU busy >= 85% | 0.0 | FAIL (instrument, see below) |
  | teacher entropy away from extremes | 3.716 of max 11.09 | PASS |
  | feat_std > 0.1x initial | 0.529x | PASS |
  | dev cross-source mAP >= ImageNet + 0.01 | **0.0680 vs 0.1110** | **FAIL** |

  The registered path therefore ends at "stop". Continuing is a deviation, and it is made with every result in hand.
- **The GPU-busy failure is a broken meter, not an idle GPU.** `runs/full_seed0/gpu_util.csv` is almost all zeros on this host, while the same run sustained 436 samples/s with a 0.08% data wait and a measured 29.6 GB of allocated device memory. No idle-GPU account is consistent with those three. The reading is treated as missing, not as failed; it is not used to justify anything here.
- **Change:** seed 0 resumes from `ckpt-step000013700.pt` (epoch 10) and runs to **step 34,250, epoch 25** - the G2 checkpoint exactly as registered - under `configs/full.yaml` with `run.stop_at_step: 34250`. `config_hash()` is `c900494f6d` for both `pilot.yaml` and `full.yaml`, so the pilot is literally the main run's first 10 epochs and the resume changes no science. `stop_at_step` is a non-science key. **No new gate and no new threshold is invented**: epoch 25 and G2's three registered criteria (dev cross-source mAP >= CellProfiler's dev value; dev M1 >= CellProfiler - 0.01; position-probe row accuracy <= 1.5x CellProfiler's) are applied unchanged. The run stops there and starts nothing further.
- **Reason:** criterion (c) exists to catch broken augmentations or normalisation before the main run is paid for. The inspection the gate prescribes has now actually been carried out, which it had not been when D5 was written:
  - **Normalisation parity confirmed empirically**, not only by reading code: `results/augment_inspection.json` measures global crops reaching the ViT at per-channel mean within 0.084 of zero and std 0.989-1.024, and local crops at mean within 0.114 and std 0.985-1.051.
  - **No shortcut found.** Every probe sits at its baselines: `source_probe_raw` is 1.00 for us, 1.00 for ImageNet-frozen and 0.994 for random init, so source being linearly decodable from raw embeddings is a property of the images, not of our training; `source_probe_post` 0.32-0.35 against baselines 0.338 and 0.294; `batch_probe_post` 0.15-0.19 against 0.161 and 0.184; position-column 0.63-0.69 against random init's 0.656 at a chance of 0.5 (D4).
  - **One unexplained observation:** `same_well_gap` is 0.039-0.044 for us against 0.020 (ImageNet) and 0.026 (random init). It is the only diagnostic outside both baselines. It is recorded as open; no mechanism is claimed for it.
  - So the failure mode (c) is designed to detect is **absent**. What (c) measured instead is a 10-epoch from-scratch DINO against a fully-trained ImageNet ViT, read at the exact step the LR schedule first reaches its peak.
- **The argument that (c) was mis-specified is being tested, not asserted.** It is an argument made after two failures, which is the weakest position from which to make it, so it is not used to wave the gate through to the full plan. Epoch 25 is the cheapest pre-registered point that settles it, and G2 is a real gate with a pre-planned fallback (DESIGN §5.4: stop, keep the checkpoint, skip seed 1 and the ablations, and write up the evaluation study).
- **Prediction, recorded before the run starts:** dev cross-source mAP at epoch 25 is expected to land **between 0.09 and 0.12**. Epoch 10 is 0.0680, and the epoch 9 -> 10 step was **+0.0109**, the largest single-epoch gain of the pilot, arriving exactly as the LR peaked - which is the one piece of evidence favouring continuation, and a single point. On that range **G2 is predicted to FAIL** its primary criterion, since CellProfiler's dev value is 0.1480; the top of the range would clear the old G1 bar of 0.1110 but not G2's. The decision this run informs is therefore not "did G2 pass" but **whether the curve bends upward once training runs at full LR**: flat or near-flat at epoch 25 ends the training arm and triggers the evaluation study; a clear bend is the case for re-specifying (c) and paying for the full plan. Recorded so that neither outcome can be reinterpreted afterwards.
- **Spending:** about 20,550 further steps, ~4.5 h at the measured 1.26 steps/s wall-clock, on an already-rented instance. source_6 remains locked and no held-out number has been computed.
- **Results seen when made:** yes - the complete G1 pilot trajectory, both dev baselines, the CellProfiler dev scoring, the augmentation inspection and all shortcut probes, as above.

## D9. G2 fails; the training arm stops and the registered fallback takes effect (2026-12-28)

- **Registered (DESIGN §5.4):** at epoch 25, dev cross-source mAP >= CellProfiler's dev value; dev M1 >= CellProfiler - 0.01; position-probe row accuracy <= 1.5x CellProfiler's. On failure: "Stop the main run. Keep the checkpoint, skip seed 1 and the ablations (saving about $200), and write up an **evaluation study**: baselines against CellProfiler under position and batch controls."
- **Result: G2 FAIL.**

  | Criterion | Measured | Target | Verdict |
  |---|---|---|---|
  | dev cross-source mAP >= CellProfiler | 0.0745 | 0.1480 | FAIL |
  | dev M1 >= CellProfiler - 0.01 | 0.1017 | 0.1720 | FAIL |
  | position-probe row <= 1.5x CellProfiler | 0.1078 | 0.1163 | **PASS** |
  | throughput, data wait, entropy, feat_std | 435.6/s, 0.07%, 7.478, 0.613x | - | PASS |
  | GPU busy | 0.0 | >= 85% | broken meter, see D8 |

- **The gate scored epoch 20, not epoch 25, and that is an execution error of ours.** `configs/pilot.yaml` sets `eval.dev_every_epochs: 1`; `configs/full.yaml` sets it to **10**. The resume ran under `full.yaml`, so dev evaluations fell at epochs 10 and 20 only, and epoch 25 - the gate's own checkpoint - received none. `check_gates.py g2` reads the last dev row, so it read step 27,400. The cadence change was not noticed before launching a 3.5 h run **whose entire purpose was the shape of the trajectory**, and it cost the per-epoch curve the run was paid for: two points were collected where fifteen were available.
  - **Recovered after the fact:** epoch 25 was evaluated from `ckpt-epoch0025.pt` with `scripts/dev_eval.py`, giving dev cross-source mAP **0.0775**, M1 0.0989, position row 0.0629, `same_well_gap` 0.0361 (`results/dev_ours_epoch25.json`, copied to `evidence/g2_run_seed0/`). This is a post-hoc measurement of a saved checkpoint, not a reading from the training loop, and `evidence/g2_run_seed0/dev_log.csv` therefore ends at epoch 20. Any write-up must say so rather than leave the two files to be reconciled.
  - The recovered number does not change the verdict: it fails the same two criteria by the same margin.
- **The trajectory, which is what the run was for:** 0.0680 (epoch 10, end of warmup) -> 0.0745 (epoch 20) -> 0.0775 (epoch 25). That is **+0.0006 per epoch** across 15 epochs at full learning rate, linear and slow. Held at that rate, epoch 100 reaches about **0.12**: past ImageNet-frozen (0.1010) but short of CellProfiler (0.1480). **The curve does not bend.**
- **Prediction check (D8 recorded 0.09-0.12 before the run):** the outcome, 0.0775, is **below the recorded range**. D5 predicted 0.075 and got 0.0680. Both predictions were optimistic and both were wrong in the same direction, which is worth carrying into any future estimate from this trajectory.
- **Reading, as pre-committed in D8:** "flat or near-flat at epoch 25 ends the training arm and triggers the evaluation study; a clear bend is the case for re-specifying (c) and paying for the full plan." The measured result is the flat branch. **The training arm stops here.** Seed 1 and the three ablations are not run; `runs/full_seed0/ckpt-epoch0025.pt` is kept.
- **Two observations recorded, neither a criterion:**
  - **The position probe improved into compliance.** Row accuracy was 0.1291 at epoch 10 (above the 0.1163 limit) and 0.1078 at epoch 20, 0.0629 at epoch 25. Training is removing positional information, which is the direction the gate wants; it is simply not building retrieval power alongside it.
  - **Teacher entropy rose from 3.716 to 7.478** against a maximum of 11.09. No collapse in either direction and the criterion passes, but the drift toward the high-entropy end across 15 epochs is recorded as unexplained, as is `same_well_gap`, still 0.036 at epoch 25 against baselines of 0.020 (ImageNet) and 0.026 (random init).
- **What is not concluded.** This does not show that self-supervised pretraining cannot work on Cell Painting, and it is not evidence about DINO in general. It shows that **this configuration, at a quarter of the registered schedule, is not on a trajectory that justifies paying for the rest**. Two confounds were never separated and cannot be settled by this evidence: a 5-channel encoder trained from scratch against a 3-channel encoder pretrained on ImageNet, and a 100-epoch budget against the 300-800 epochs published DINO runs use. Both remain open questions, not findings.
- **Evidence:** `evidence/g2_run_seed0/` (G2 report, both trajectories, the epoch-25 evaluation, the training-shard augmentation inspection, epoch-25 embeddings) and `evidence/g1_pilot_seed0_rerun/`. Dev embeddings for ImageNet-frozen, random init, the epoch-10 pilot and epoch 25 are on disk, so every registered metric can be recomputed without the instance.
- **Results seen when made:** yes - all dev results. **source_6 has never been unlocked and no held-out number has been computed at any point in this project.**
