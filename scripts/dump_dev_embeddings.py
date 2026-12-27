"""Write one encoder's dev-cache site embeddings to parquet, so scoring survives the dev cache.

    python scripts/dump_dev_embeddings.py --config configs/full.yaml \
        --encoder imagenet_dino --out evidence/embeddings/imagenet_dino.parquet

This is an output-only companion to scripts/dev_eval.py: it calls the same check_shards_resample,
build_encoder and embed_dev_shards, and writes the frame that dev_eval.py discards after scoring.
It computes no metric and is not part of any gate, so it is not pre-registered analysis code --
the point is that every registered metric is a function of these embeddings, so with them on disk
the evaluation study can be re-scored, re-controlled or re-metricked without the 27 GB dev cache
(DESIGN.md 5.4 fallback; the caches die with a rented instance, see DEVIATIONS.md D6).

source_6 is never in the dev cache, so the held-out lock is untouched by this dump.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works under python -I

import argparse
import json

import torch

from cellpaint_encoder.config import load_config
from cellpaint_encoder.data.resample import check_shards_resample
from cellpaint_encoder.embed.run import embed_dev_shards
from cellpaint_encoder.train.loop import resolve_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--encoder", required=True, help="imagenet_dino | random_init | ours=<ckpt or teacher_backbone.pt>"
    )
    ap.add_argument("--out", required=True, help="parquet path for the site embeddings")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    if cfg.run.threads:
        torch.set_num_threads(cfg.run.threads)
    device = resolve_device(cfg.run.device)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from embed import build_encoder  # scripts/embed.py

    check_shards_resample(cfg.data.dev_shards_dir, cfg.data, "dev shards")  # R7
    enc = build_encoder(a.encoder, cfg, device, None)
    sites = embed_dev_shards(enc, cfg.data.dev_shards_dir, cfg.eval.batch_size)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(out, index=False)

    emb_cols = [c for c in sites.columns if c.startswith("e") and c[1:].isdigit()]
    meta = {
        "encoder": a.encoder,
        "out": str(out),
        "n_sites": int(len(sites)),
        "embed_dim": len(emb_cols),
        "dtype": str(sites[emb_cols[0]].dtype),
        "bytes": int(out.stat().st_size),
        "sources": sorted(sites["source"].unique().tolist()) if "source" in sites else None,
        "dev_shards_dir": str(cfg.data.dev_shards_dir),
    }
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
