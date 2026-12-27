#!/usr/bin/env python3
"""Fingerprint the training rows of a manifest, so a rebuilt manifest can be compared with the one
a previous run used (DEVIATIONS.md D6).

The recipe is fixed here so the number is reproducible: take the rows with ``train == True``, keep
the identity columns below, sort by them, and SHA-256 the resulting CSV bytes.

    python scripts/manifest_fingerprint.py [--manifest data/manifest.parquet] [--expect <hash>]

Exits non-zero if ``--expect`` is given and the hash differs, or if ``--expect-rows`` is given and
the row count differs.

Reference values, measured on 2026-12-26 on the manifest the G1 pilot's caches were built from,
after the `drop_incomplete_sites` fix of commit fc55ab2:

    rows = 178467

The 2026-12-26 run also recorded a training-row hash of ``d7cfabf20b06c64b`` (16 hex characters),
computed ad hoc before this script existed; its recipe was not written down, so a rebuild is not
expected to reproduce that exact string and it is kept only as a historical note. **The row count
is the check that carries over.** Record the hash this script prints on the first rebuild and
compare against it from then on.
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
