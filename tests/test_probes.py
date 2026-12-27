from cellpaint_encoder.eval.probes import position_probe, same_well_gap, source_probe
from synthetic_wells import make_wells


def test_planted_position_signal_detected():
    meta, X = make_wells(
        seed=0,
        cpd_signal=0.0,
        position_signal=3.0,
        n_dmso=40,
        shared_platemap=True,
        plates_per_source=5,
        sources=("source_2",),
    )
    # DMSO wells at random positions: plant a smooth row/col code so the probe can generalise
    import numpy as np

    rng = np.random.default_rng(0)
    code_r, code_c = rng.normal(size=(16, 32)) * 3, rng.normal(size=(24, 32)) * 3
    X = X + code_r[meta.row.to_numpy()] + code_c[meta.col.to_numpy()]
    dm = meta.is_dmso.to_numpy()
    r = position_probe(meta, X, dm)
    assert r["bal_acc_row"] > 3 * r["chance_row"] and r["bal_acc_col"] > 3 * r["chance_col"]
    assert r["edge_auc"] > 0.6


def test_no_position_signal_is_near_chance():
    meta, X = make_wells(
        seed=1, cpd_signal=0.0, position_signal=0.0, n_dmso=40, plates_per_source=5, sources=("source_2",)
    )
    r = position_probe(meta, X, meta.is_dmso.to_numpy())
    assert r["bal_acc_row"] < 2.5 * r["chance_row"] and r["bal_acc_col"] < 2.5 * r["chance_col"]
    assert 0.3 < r["edge_auc"] < 0.7


def test_too_few_plates_returns_nan_with_note():
    meta, X = make_wells(seed=2, plates_per_source=1, sources=("source_2",))
    r = position_probe(meta, X, meta.is_dmso.to_numpy())
    assert r["bal_acc_row"] != r["bal_acc_row"] and "note_row" in r  # NaN


def test_source_probe_and_same_well_gap():
    meta, X = make_wells(seed=3, source_signal=4.0, position_signal=2.0, n_dmso=20, shared_platemap=False)
    s = source_probe(meta, X)
    assert s["bal_acc_source"] > 0.9 and s["silhouette_source"] > 0
    g = same_well_gap(meta, X)
    assert set(g) >= {"within_same_well", "within_diff_well", "across_same_well", "across_diff_well"}


def test_chance_is_set_by_the_labels_present_not_the_plate_format():
    """On the anchor plates the DMSO wells of sources 2/3/8 occupy only columns 2 and 23, so the
    column probe is binary and its chance level is 0.5, not 1/24. Rows span the plate, so the row
    chance stays 1/16."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n_plates, rows_per_plate = 8, 16
    recs = []
    for p in range(n_plates):
        for r in range(rows_per_plate):
            for c in (1, 22):  # columns 2 and 23, as the real anchor platemaps lay them out
                recs.append({"plate": f"P{p}", "row": r, "col": c, "is_dmso": True})
    meta = pd.DataFrame(recs)
    X = rng.normal(size=(len(meta), 16))

    r = position_probe(meta, X, meta.is_dmso.to_numpy())
    assert r["n_col_labels"] == 2
    assert r["chance_col"] == 0.5
    assert r["n_row_labels"] == 16
    assert r["chance_row"] == 1 / 16
    assert r["plate_format"] == [16, 24]
