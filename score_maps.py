"""Convert a new dataset of aligned binary predictions to a decision-analysis CSV."""
import argparse
from pathlib import Path
import numpy as np
from evaluate import pixel_counts, save


def convert(folder, destination, dataset):
    """Each file has an aligned stack of reference masks and model predictions."""
    rows = []
    models = sorted(p for p in folder.iterdir() if p.is_dir() and (p / "clean.npz").exists())
    if not models:
        raise ValueError("Expected at least one model directory containing clean.npz")
    clean = None
    for model in models:
        for path in sorted(model.glob("*.npz")):
            condition = path.stem
            with np.load(path, allow_pickle=False) as arrays:
                reference = arrays["reference"]
                if clean is None:
                    clean = reference.copy()
                elif not np.array_equal(reference, clean):
                    raise ValueError(f"Reference masks differ: {path}")
                names = ("CLEAN",) if condition == "clean" else ("T1", "T2")
                for name in names:
                    tp, fp, fn, tn = pixel_counts(reference, arrays[name])
                    rows.append(dict(dataset=dataset, condition=condition, model=model.name,
                                     port=name, tp=tp, fp=fp, fn=fn, tn=tn))
    destination.mkdir(exist_ok=True, parents=True)
    target = destination / "degradation_counts.csv"
    if target.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    save(target, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--dataset", default="custom")
    args = cli.parse_args()
    convert(args.folder, args.destination, args.dataset)
