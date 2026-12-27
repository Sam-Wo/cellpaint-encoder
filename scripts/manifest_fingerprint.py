#!/usr/bin/env python3
"""Fingerprint the training rows of a manifest, so a rebuilt manifest can be compared with the one
a previous run used (DEVIATIONS.md D6).

The recipe is fixed here so the number is reproducible: take the rows with ``train == True``, keep
the identity columns below, sort by them, and SHA-256 the resulting CSV bytes.

    python scripts/manifest_fingerprint.py [--manifest data/manifest.parquet] [--expect <hash>]

Exits non-zero if ``--expect`` is given and the hash differs, or if ``--expect-rows`` is given and
the row count differs.

Reference values:

    rows = 178467   # 2026-12-26, the manifest the G1 pilot's caches were built from
    hash = ab1d8a66a6791ac3501a9b5b23300c2f4dae552d410e73c4f6c6df7f1f565bd9   # 2026-12-27

The row count comes from the 2026-12-26 manifest, after the `drop_incomplete_sites` fix of commit
fc55ab2 and the manual repair that build needed. The hash was first measured on the 2026-12-27
rebuild, which this script postdates; that rebuild reproduced the same 178,467 rows on a fresh
instance from the registered code with **no** manual repair, which is what D6 claims. Both values
are checked by `pod.sh cache`.

The 2026-12-26 run also recorded a training-row hash of ``d7cfabf20b06c64b`` (16 hex characters),
computed ad hoc before this script existed; its recipe was not written down, so it is kept only as
a historical note and is not comparable with the hash above.
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import pandas as pd

# Identity of a training row: which site it is and which image each channel reads.
ID_COLS = [
    "source",
    "batch",
    "plate",
    "well",
    "site",
    "key_DNA",
    "key_ER",
    "key_RNA",
    "key_AGP",
    "key_Mito",
]


def fingerprint(m: pd.DataFrame) -> tuple[int, str]:
    """Return (number of training rows, SHA-256 of the sorted training-row identity columns)."""
    missing = [c for c in ID_COLS + ["train"] if c not in m.columns]
    if missing:
        raise SystemExit(f"manifest is missing columns: {missing}")
    t = m.loc[m["train"].astype(bool), ID_COLS].sort_values(ID_COLS).reset_index(drop=True)
    payload = t.to_csv(index=False).encode()
    return len(t), hashlib.sha256(payload).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--expect", help="fail unless the hash starts with this (any prefix length)")
    ap.add_argument("--expect-rows", type=int, help="fail unless the training-row count is this")
    a = ap.parse_args()

    n, h = fingerprint(pd.read_parquet(a.manifest))
    print(f"manifest {a.manifest}")
    print(f"training rows {n}")
    print(f"training hash {h}")

    bad = False
    if a.expect_rows is not None and n != a.expect_rows:
        print(f"MISMATCH rows: got {n}, expected {a.expect_rows}", file=sys.stderr)
        bad = True
    if a.expect and not h.startswith(a.expect):
        print(f"MISMATCH hash: got {h}, expected prefix {a.expect}", file=sys.stderr)
        bad = True
    print("manifest fingerprint OK" if not bad else "manifest fingerprint MISMATCH")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
