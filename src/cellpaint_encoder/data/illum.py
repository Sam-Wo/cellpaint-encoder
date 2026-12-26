"""Illumination correction: ``corrected = raw / illum`` (CellProfiler convention, DESIGN.md 1.1).

Rule from the design: read dtype and shape from the ``.npy`` header, never assume them (most
sources store float32 at native size; source_7 stores **uint16** at 1080x1280, measured
2026-12-26, where DESIGN 1.1 guessed float16 from the file size). Loaded with
``allow_pickle=False``.

Any numeric dtype is accepted and cast to float32. An integer field is a float field times a
constant, and a constant scale on illum cancels exactly in the per-plate affine map of
DESIGN 1.1 step 2, because the lo/hi percentiles are measured on the same corrected sites
(verified on real source_7 sites: identical uint8 tiles up to +/-1 of float rounding). See
DEVIATIONS.md D3.
"""

from __future__ import annotations

import io

import numpy as np


def read_npy_header(data: bytes) -> tuple[np.dtype, tuple[int, ...], bool]:
    f = io.BytesIO(data)
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    return np.dtype(dtype), tuple(shape), bool(fortran)


def load_illum(data: bytes, expect_shape: tuple[int, int] | None = None) -> np.ndarray:
    dtype, shape, _ = read_npy_header(data)
    if dtype.kind not in "fiu":
        raise ValueError(f"illumination function has non-numeric dtype {dtype}")
    if len(shape) != 2:
        raise ValueError(f"illumination function is not 2-D: {shape}")
    if expect_shape is not None and tuple(shape) != tuple(expect_shape):
        raise ValueError(f"illum shape {shape} != image shape {expect_shape}")
    arr = np.load(io.BytesIO(data), allow_pickle=False)
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError("illumination function has non-positive or non-finite values")
    return arr


def apply_illum(raw: np.ndarray, illum: np.ndarray) -> np.ndarray:
    if raw.shape != illum.shape:
        raise ValueError(f"image {raw.shape} vs illum {illum.shape}")
    return raw.astype(np.float32) / illum
