"""Evaluate nnU-Net MS3SEG predictions against held-out abWMH masks.

Run this only after predictions are finalized. It never participates in model
selection or inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Metrics JSON path; per-case CSV is written beside it")
    return parser.parse_args()


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=1))}


def main() -> None:
    args = parse_args()
    predictions = args.predictions.resolve()
    references = args.references.resolve()
    output = args.output.resolve()
    if not predictions.is_dir() or not references.is_dir():
        raise NotADirectoryError("--predictions and --references must be existing directories")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics: {output}")

    reference_paths = sorted(references.glob("MS3SEG_*.nii.gz"))
    if len(reference_paths) != 100:
        raise ValueError(f"Expected 100 MS3SEG reference masks, found {len(reference_paths)}")

    rows: list[dict] = []
    total_tp = total_fp = total_fn = total_tn = 0
    for reference_path in reference_paths:
        prediction_path = predictions / reference_path.name
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Missing prediction: {prediction_path}")
        reference = nib.load(str(reference_path))
        prediction = nib.load(str(prediction_path))
        if reference.shape != prediction.shape or not np.allclose(reference.affine, prediction.affine, atol=1e-4):
            raise ValueError(f"Prediction geometry does not match reference: {reference_path.name}")

        target = np.asanyarray(reference.dataobj) > 0
        predicted = np.asanyarray(prediction.dataobj) > 0
        tp = int(np.logical_and(predicted, target).sum())
        fp = int(np.logical_and(predicted, ~target).sum())
        fn = int(np.logical_and(~predicted, target).sum())
        tn = int(target.size) - tp - fp - fn
        denominator = 2 * tp + fp + fn
        dice = 1.0 if denominator == 0 else (2 * tp) / denominator
        rows.append({
            "case_id": reference_path.name.removesuffix(".nii.gz"),
            "dice": dice,
            "precision": safe_ratio(tp, tp + fp),
            "recall": safe_ratio(tp, tp + fn),
            "accuracy": safe_ratio(tp + tn, tp + tn + fp + fn),
            "reference_lesion_voxels": int(target.sum()),
            "predicted_lesion_voxels": int(predicted.sum()),
            "true_positive_voxels": tp,
            "false_positive_voxels": fp,
            "false_negative_voxels": fn,
            "true_negative_voxels": tn,
        })
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_name(output.stem + "_per_case.csv")
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    macro_precision = [row["precision"] for row in rows if row["precision"] is not None]
    macro_recall = [row["recall"] for row in rows if row["recall"] is not None]
    global_dice = safe_ratio(2 * total_tp, 2 * total_tp + total_fp + total_fn)
    results = {
        "dataset": "MS3SEG",
        "reference_label": "abWMH",
        "cases": len(rows),
        "patient_macro_dice": mean_std([row["dice"] for row in rows]),
        "patient_macro_precision": mean_std(macro_precision),
        "patient_macro_recall": mean_std(macro_recall),
        "patient_macro_accuracy": mean_std([row["accuracy"] for row in rows]),
        "pooled_voxel_dice": global_dice,
        "pooled_voxel_accuracy": safe_ratio(total_tp + total_tn, total_tp + total_tn + total_fp + total_fn),
        "accuracy_scope": "all voxels in the full NIfTI grid, including non-brain background",
        "per_case_csv": str(csv_path),
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(f"Evaluated {len(rows)} MS3SEG cases")
    print(f"Patient-macro Dice: {results['patient_macro_dice']['mean']:.4f} ± {results['patient_macro_dice']['std']:.4f}")
    print(f"Pooled voxel Dice: {global_dice:.4f}")
    print(f"Wrote {output} and {csv_path}")


if __name__ == "__main__":
    main()
