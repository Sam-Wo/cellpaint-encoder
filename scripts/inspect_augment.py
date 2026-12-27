#!/usr/bin/env python3
"""Inspect the training augmentation as the trainer actually builds it (DEVIATIONS.md D5).

The G1 gate's response to a (c) failure is "inspect augmentations and normalisation". Normalisation
was inspected by reading the code (D5). This covers the augmentation *content*, which needs tiles:

* per-channel mean and std at the ViT input, for global crops, local crops and the untouched tile,
  so a scale or centring mismatch between what the student sees and what evaluation feeds the
  encoder would show up as a shifted distribution;
* how much of each local crop is background, since 6 of the 8 crops are 96 px and a DINO local crop
  that holds no cells teaches nothing;
* the realised crop-scale jitter.

Read-only: it loads tiles from a cache and runs the augmentation on them. It trains nothing and
writes nothing but its report.

    python scripts/inspect_augment.py --config configs/full.yaml --shards data/shards/dev \
        --batches 8 --out results/augment_inspection.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works under python -I

import argparse
import json

import numpy as np
import torch

from cellpaint_encoder import CHANNELS
from cellpaint_encoder.config import load_config
from cellpaint_encoder.data.augment_gpu import MultiCropAugment
from cellpaint_encoder.data.shards import TileDataset, collate_tiles, load_index
from cellpaint_encoder.train.loop import _channel_stats, resolve_device


def _stats(x: torch.Tensor) -> dict:
    """Per-channel mean/std of a [B, C, H, W] batch, plus the overall range."""
    f = x.float()
    return {
        "per_channel_mean": [round(v, 4) for v in f.mean(dim=(0, 2, 3)).tolist()],
        "per_channel_std": [round(v, 4) for v in f.std(dim=(0, 2, 3)).tolist()],
        "min": round(float(f.min()), 4),
        "max": round(float(f.max()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shards", default=None, help="default: the config's dev shards")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--empty-pct",
        type=float,
        default=10.0,
        help="a crop counts as near-empty if its foreground fraction is below this percent",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()

    cfg = load_config(a.config, a.overrides)
    device = resolve_device(cfg.run.device)
    mean, std = _channel_stats(cfg)
    d = cfg.dino
    aug = MultiCropAugment(
        d.aug, d.global_crop_size, d.local_crop_size, d.n_local_crops, d.scale_jitter, mean, std
    )
    shards = a.shards or cfg.data.dev_shards_dir
    index = load_index(shards)
    ds = TileDataset(index, shards)
    rng = np.random.default_rng(cfg.run.seed)
    picks = rng.choice(len(ds), size=min(a.batches * a.batch_size, len(ds)), replace=False)

    g = torch.Generator(device=device).manual_seed(cfg.run.seed)
    acc: dict[str, list] = {"global": [], "local": [], "tile": []}
    empty_local, n_local, fg_fracs = 0, 0, []

    # The foreground threshold is set on the raw uint8 tile, where 0 is the plate's 0.1st
    # percentile after illumination correction, so "background" means near that floor.
    for b in range(a.batches):
        sel = picks[b * a.batch_size : (b + 1) * a.batch_size]
        if not len(sel):
            break
        t = collate_tiles([ds[int(i)] for i in sel]).to(device)  # uint8 [B, C, H, W]
        acc["tile"].append(_stats(t.float() / 255.0))
        crops = aug(t, g)
        for i, c in enumerate(crops):
            acc["global" if i < 2 else "local"].append(_stats(c))
        for c in crops[2:]:
            # un-normalise back to 0-1 to judge foreground on the same scale as the tile
            m = torch.tensor(mean, device=c.device).view(1, -1, 1, 1)
            s = torch.tensor(std, device=c.device).view(1, -1, 1, 1)
            raw = c * s + m
            fg = (raw > 0.05).float().mean(dim=(1, 2, 3))  # fraction of pixels above the floor
            fg_fracs.extend(fg.tolist())
            empty_local += int((fg * 100 < a.empty_pct).sum())
            n_local += len(fg)

    def merge(rows: list[dict]) -> dict:
        if not rows:
            return {}
        return {
            "per_channel_mean": [
                round(float(np.mean([r["per_channel_mean"][i] for r in rows])), 4)
                for i in range(len(CHANNELS))
            ],
            "per_channel_std": [
                round(float(np.mean([r["per_channel_std"][i] for r in rows])), 4)
                for i in range(len(CHANNELS))
            ],
            "min": round(min(r["min"] for r in rows), 4),
            "max": round(max(r["max"] for r in rows), 4),
        }

    out = {
        "shards": str(shards),
        "channels": list(CHANNELS),
        "channel_mean_used": mean,
        "channel_std_used": std,
        "n_tiles": int(len(picks)),
        "tile_0_1": merge(acc["tile"]),
        "global_crops_at_vit_input": merge(acc["global"]),
        "local_crops_at_vit_input": merge(acc["local"]),
        "local_crop_foreground": {
            "n_local_crops": n_local,
            "mean_fg_fraction": round(float(np.mean(fg_fracs)), 4) if fg_fracs else None,
            "p05_fg_fraction": round(float(np.percentile(fg_fracs, 5)), 4) if fg_fracs else None,
            "near_empty_pct": round(100 * empty_local / n_local, 2) if n_local else None,
            "near_empty_threshold_pct": a.empty_pct,
        },
    }
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
