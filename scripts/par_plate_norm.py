"""Build ``data/plate_norm.json`` by calling the registered ``compute_plate_norms`` per plate.

The serial loop inside ``write_shards.py`` normalises one plate at a time with
``data.s3_workers`` threads, which is bound by one Python process (~100 MB/s here) and takes
hours for 392 plates. Plates are independent by construction: each plate's percentiles are
computed from that plate's own normalisation sites. This driver therefore runs the **same
function**, with the same arguments and the same manifest, one plate per worker process.

It is wall-clock only, not a science change (DEVIATIONS.md, "Note on the plate normalisation
driver"). Two guards keep it honest:

* each plate is written to its own file under ``data/plate_norm_parts/``, so a crash or a
  pre-emption loses nothing and a rerun skips finished plates;
* if ``data/plate_norm.serial.json`` exists (values the serial loop had already written), every
  plate it holds is compared with the parallel value and the run **stops** on any difference,
  before anything is written to ``data/plate_norm.json``.

Usage, from the repo root, after ``build_manifest.py``:

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/par_plate_norm.py --config configs/full.yaml

``write_shards.py`` then finds every plate already present and recomputes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works under python -I

import pandas as pd

from cellpaint_encoder.config import load_config
from cellpaint_encoder.data.gallery import Gallery
from cellpaint_encoder.data.plate_norm import compute_plate_norms
from cellpaint_encoder.data.sites import IllumCache

_W: dict = {}


def _init(config: str, overrides: list[str]) -> None:
    cfg = load_config(config, overrides)
    m = pd.read_parquet(cfg.data.manifest)
    _W.update(
        dc=cfg.data,
        m=m[m.norm],
        g=Gallery(mirror=cfg.data.raw_mirror, byte_cap=cfg.data.byte_cap, ledger=False),
        parts=Path(cfg.data.manifest).with_name("plate_norm_parts"),
        threads=max(1, cfg.data.s3_workers // 16),
    )


def _one(plate: str) -> dict:
    dc, g = _W["dc"], _W["g"]
    return compute_plate_norms(
        _W["m"],
        g,
        IllumCache(g, max_plates=4),
        _W["parts"] / f"{plate}.json",
        dc.pct_lo,
        dc.pct_hi,
        dc.manifest_seed,
        _W["threads"],
        {plate},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--procs", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    manifest = Path(cfg.data.manifest)
    final = manifest.with_name("plate_norm.json")
    parts = manifest.with_name("plate_norm_parts")
    parts.mkdir(parents=True, exist_ok=True)

    m = pd.read_parquet(manifest)
    plates = sorted(m[m.norm].plate.unique())
    ref_path = manifest.with_name("plate_norm.serial.json")
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {}
    print(f"{len(plates)} plates, {a.procs} processes, {len(ref)} serial plates to compare against")

    t0 = time.time()
    norms: dict = {}
    with ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.config, a.overrides)) as ex:
        futs = [ex.submit(_one, p) for p in plates]
        for i, f in enumerate(as_completed(futs), 1):
            norms.update(f.result())
            if i % 20 == 0 or i == len(plates):
                print(f"{i}/{len(plates)} plates, {time.time() - t0:.0f} s", flush=True)

    missing = sorted(set(plates) - set(norms))
    if missing:
        sys.exit(f"NORM CHECK FAILED: {len(missing)} plates missing, e.g. {missing[:5]}")
    differ = [p for p in ref if norms.get(p) != ref[p]]
    print(f"compared {len(ref)} serial plates: {len(differ)} differ")
    if differ:
        sys.exit(f"NORM CHECK FAILED: parallel != serial for {differ[:5]}")

    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps({p: norms[p] for p in plates}, indent=1), encoding="utf-8")
    os.replace(tmp, final)
    print(f"NORM_OK {len(norms)} plates in {time.time() - t0:.0f} s -> {final}", flush=True)


if __name__ == "__main__":
    main()
