"""Offline paired evaluation from pixel counts. No model or network access required."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PORTS = ("T1", "T2")
MASKS = ("ARS", "Grad")
FIELDS = ("tp", "fp", "fn", "tn")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pixel_counts(reference, prediction):
    """Return TP, FP, FN, TN from aligned, binary map(s), 1 = change."""
    a, b = np.asarray(reference), np.asarray(prediction)
    if a.shape != b.shape or not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Expected aligned binary arrays")
    return np.bincount(2*a.astype(np.int64).ravel()+b.astype(np.int64).ravel(),
                       minlength=4)[::-1]


def f1(counts):
    """Pool counts first. A zero denominator is undefined, not a perfect score."""
    c = np.asarray(counts)
    if c.shape[-1] != 4 or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Invalid confusion counts")
    tp, fp, fn, _ = np.moveaxis(c, -1, 0)
    denominator = 2*tp + fp + fn
    if (denominator == 0).any():
        raise ValueError("Undefined F1: no positive prediction or reference")
    return 2*tp/denominator


def interval(name, values):
    # The first entry always uses every scene once.
    lo, hi = np.quantile(values[1:], [.025, .975])
    return {name: values[0], name+"_low": lo, name+"_high": hi}


def spatial(data, output, draws, seed):
    rows = list(read(data / "scene_counts.csv"))
    scene_ids = sorted({int(r["scene"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    n = len(scene_ids)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(draws, n))
    # Shared multiplicities preserve scene pairing across ports, masks and groups.
    w = np.vstack([np.ones(n, dtype=np.int64),
                   *[np.bincount(i, minlength=n) for i in indices]])
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(lst.index(value) for lst, value in (
            (scene_ids, int(row["scene"])), (seeds, int(row["seed"])),
            (MASKS, row["mask"]), (PORTS, row["port"])))
        group = groups[row["group"]]
        if key in group:
            raise ValueError(f"Duplicate scene record: {key}")
        group[key] = [int(row["n"])]+[int(row[prefix+k]) for prefix in ("clean_", "") for k in FIELDS]
    if "All" not in groups or len(groups["All"]) != n*len(seeds)*4:
        raise ValueError("Missing overall scene records")
    results, paired, gaps = [], [], {}
    for group, records in sorted(groups.items()):
        values = np.zeros((n, len(seeds), 2, 2, 9), dtype=np.int64)
        for key, record in records.items():
            values[key] = record
        if (values < 0).any() or not np.all(values[..., :5] == values[:, :1, :1, :1, :5]):
            raise ValueError("Counts or scene membership differ between matched conditions")
        if not np.all(values[...,1]+values[...,3] == values[...,5]+values[...,7]):
            raise ValueError("Inconsistent reference area")
        if not np.all(values[...,1:5].sum(-1) == values[...,5:].sum(-1)):
            raise ValueError("Inconsistent pixel totals")
        pooled = (w @ values.reshape(n, -1)).reshape(-1, len(seeds), 2, 2, 9)
        clean = f1(pooled[:, 0, 0, 0, 1:5])
        scores = f1(pooled[..., 5:]).mean(axis=1)
        for index, mask in enumerate(MASKS):
            x, y = scores[:, index, :].T
            gap = 100*(x-y)
            gaps[group, mask] = gap
            results.append(dict(group=group, mask=mask, n=pooled[0,0,index,0,0],
                                clean=clean[0], T1=x[0], T2=y[0], W=min(x[0],y[0]),
                                **interval("gap_pp", gap),
                                **interval("loss1", clean-x), **interval("loss2", clean-y),
                                **interval("rel1_pct", 100*(clean-x)/clean),
                                **interval("rel2_pct", 100*(clean-y)/clean)))
        paired.append(dict(group=group, **interval("grad_minus_ars_pp",
                            gaps[group, "Grad"]-gaps[group, "ARS"])))
    save(output / "subgroups.csv", results)
    save(output / "mask_contrasts.csv", paired)
    if {"Small","Tiny"} <= groups.keys():
        save(output / "area_contrasts.csv", [
            dict(mask=m, **interval("small_minus_tiny_pp", gaps["Small",m]-gaps["Tiny",m]))
            for m in MASKS])
