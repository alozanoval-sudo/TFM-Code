#!/usr/bin/env python3
"""Convert the local MSLesSeg release into a reproducible nnU-Net v2 dataset.

The converter deliberately keeps every longitudinal scan of a patient in the
same cross-validation fold. The official MSLesSeg test patients are copied only
to imagesTs and are never listed in the training splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Iterable


DATASET_ID = 501
DATASET_NAME = "MSLesSeg"
CHANNELS = (("FLAIR", "0000"), ("T1", "0001"), ("T2", "0002"))


def natural_patient_key(path: Path) -> int:
    try:
        return int(path.name.removeprefix("P"))
    except ValueError as error:
        raise ValueError(f"Expected a patient directory named P<number>, got {path}") from error


def one_file(folder: Path, suffix: str) -> Path:
    matches = sorted(folder.glob(f"*_{suffix}.nii.gz"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '*_{suffix}.nii.gz' in {folder}; found {len(matches)}."
        )
    return matches[0]


def make_case_id(patient: str, timepoint: str | None = None) -> str:
    patient_number = int(patient.removeprefix("P"))
    if timepoint is None:
        return f"P{patient_number:03d}"
    timepoint_number = int(timepoint.removeprefix("T"))
    return f"P{patient_number:03d}_T{timepoint_number:02d}"


def discover_cases(source: Path) -> tuple[list[dict], list[dict]]:
    train_root = source / "train"
    test_root = source / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(
            f"{source} must contain the MSLesSeg 'train' and 'test' directories."
        )

    train_cases: list[dict] = []
    for patient_dir in sorted(train_root.glob("P*"), key=natural_patient_key):
        if not patient_dir.is_dir():
            continue
        for timepoint_dir in sorted(patient_dir.glob("T*"), key=lambda item: int(item.name.removeprefix("T"))):
            if not timepoint_dir.is_dir():
                continue
            train_cases.append(
                {
                    "case_id": make_case_id(patient_dir.name, timepoint_dir.name),
                    "patient_id": patient_dir.name,
                    "timepoint": timepoint_dir.name,
                    "split": "train",
                    "folder": timepoint_dir,
                }
            )

    test_cases: list[dict] = []
    for patient_dir in sorted(test_root.glob("P*"), key=natural_patient_key):
        if patient_dir.is_dir():
            test_cases.append(
                {
                    "case_id": make_case_id(patient_dir.name),
                    "patient_id": patient_dir.name,
                    "timepoint": "",
                    "split": "test",
                    "folder": patient_dir,
                }
            )
    if not train_cases or not test_cases:
        raise RuntimeError("No MSLesSeg train or test cases were discovered.")
    return train_cases, test_cases


def materialise(source: Path, destination: Path, link_mode: str, replace_hardlinks: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        # Docker Desktop cannot reliably read NTFS hard links whose source is in a
        # OneDrive-mounted directory. If requested, replace only the derived link
        # with an ordinary copy; the source file is never modified or removed.
        if link_mode == "copy" and os.path.samefile(source, destination):
            if not replace_hardlinks:
                raise FileExistsError(
                    f"{destination} is a hard link to the source. Re-run with "
                    "--replace-hardlinks to replace this derived link with a copy."
                )
            destination.unlink()
        elif destination.stat().st_size == source.stat().st_size:
            return
        else:
            raise FileExistsError(
                f"Refusing to overwrite {destination}: its size differs from {source}."
            )
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            raise FileExistsError(
                f"Refusing to overwrite {destination}: its size differs from {source}."
            )
        return
    if link_mode == "hardlink":
        try:
            os.link(source, destination)
            return
        except OSError:
            # OneDrive or a different filesystem can prevent hard links. A regular
            # copy is a safe fallback and does not touch the source dataset.
            pass
    shutil.copy2(source, destination)


def validate_case(case: dict) -> None:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as error:
        raise RuntimeError("--verify requires nibabel and numpy (available in the Docker image).") from error

    folder = case["folder"]
    reference_image = None
    reference_affine = None
    for modality, _ in CHANNELS:
        image = nib.load(str(one_file(folder, modality)))
        if reference_image is None:
            reference_image = image
            reference_affine = image.affine
        elif image.shape != reference_image.shape or not np.allclose(image.affine, reference_affine):
            raise ValueError(f"Geometry mismatch in {folder}: {modality} is not aligned with FLAIR.")
    mask = nib.load(str(one_file(folder, "MASK")))
    if mask.shape != reference_image.shape or not np.allclose(mask.affine, reference_affine):
        raise ValueError(f"Geometry mismatch in {folder}: MASK is not aligned with FLAIR.")
    values = np.unique(np.asanyarray(mask.dataobj))
    if not set(values.tolist()).issubset({0, 1}):
        raise ValueError(f"Mask in {folder} is not binary; labels found: {values.tolist()[:20]}")


def grouped_splits(cases: Iterable[dict], folds: int, seed: int) -> tuple[list[dict], list[dict]]:
    by_patient: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        by_patient[case["patient_id"]].append(case["case_id"])
    if len(by_patient) < folds:
        raise ValueError(f"Cannot make {folds} folds from only {len(by_patient)} training patients.")

    rng = random.Random(seed)
    patients = list(by_patient)
    rng.shuffle(patients)
    # Allocate larger longitudinal groups first, then use the least populated fold.
    patients.sort(key=lambda patient: len(by_patient[patient]), reverse=True)
    fold_patients: list[list[str]] = [[] for _ in range(folds)]
    fold_case_counts = [0] * folds
    for patient in patients:
        index = min(range(folds), key=lambda fold: (fold_case_counts[fold], len(fold_patients[fold]), fold))
        fold_patients[index].append(patient)
        fold_case_counts[index] += len(by_patient[patient])

    splits: list[dict] = []
    report: list[dict] = []
    all_case_ids = sorted(case["case_id"] for case in cases)
    for fold, validation_patients in enumerate(fold_patients):
        validation = sorted(case_id for patient in validation_patients for case_id in by_patient[patient])
        validation_set = set(validation)
        training = [case_id for case_id in all_case_ids if case_id not in validation_set]
        splits.append({"train": training, "val": validation})
        report.append(
            {
                "fold": fold,
                "train_patients": len(by_patient) - len(validation_patients),
                "validation_patients": sorted(validation_patients, key=lambda name: int(name.removeprefix("P"))),
                "train_cases": len(training),
                "validation_cases": len(validation),
            }
        )
    return splits, report


def write_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def convert_case(
    case: dict, images_dir: Path, labels_dir: Path | None, link_mode: str, replace_hardlinks: bool
) -> None:
    for modality, channel in CHANNELS:
        materialise(
            one_file(case["folder"], modality),
            images_dir / f"{case['case_id']}_{channel}.nii.gz",
            link_mode,
            replace_hardlinks,
        )
    if labels_dir is not None:
        materialise(
            one_file(case["folder"], "MASK"),
            labels_dir / f"{case['case_id']}.nii.gz",
            link_mode,
            replace_hardlinks,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to 'MSLesSeg Dataset'.")
    parser.add_argument("--destination", type=Path, required=True, help="nnUNet_raw/Dataset501_MSLesSeg output directory.")
    parser.add_argument("--splits-output", type=Path, required=True, help="Directory in which to write splits_final.json.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="copy")
    parser.add_argument(
        "--replace-hardlinks",
        action="store_true",
        help="Replace already-created derived hard links with independent copies. Source data are never changed.",
    )
    parser.add_argument("--verify", action="store_true", help="Check every image/mask geometry and binary labels before conversion.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cases, test_cases = discover_cases(args.source)
    if args.verify:
        for case in [*train_cases, *test_cases]:
            validate_case(case)

    dataset_dir = args.destination
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    images_ts = dataset_dir / "imagesTs"
    # labelsTs is deliberately outside nnU-Net's training inputs: it retains the
    # official test ground truth for later evaluation without exposing it to training.
    labels_ts = dataset_dir / "labelsTs"
    for folder in (images_tr, labels_tr, images_ts, labels_ts):
        folder.mkdir(parents=True, exist_ok=True)

    for case in train_cases:
        convert_case(case, images_tr, labels_tr, args.link_mode, args.replace_hardlinks)
    for case in test_cases:
        convert_case(case, images_ts, labels_ts, args.link_mode, args.replace_hardlinks)

    dataset_json = {
        "channel_names": {"0": "FLAIR", "1": "T1", "2": "T2"},
        "labels": {"background": 0, "ms_lesion": 1},
        "numTraining": len(train_cases),
        "file_ending": ".nii.gz",
        "description": "MSLesSeg: binary multiple-sclerosis lesion segmentation.",
        "reference": "https://doi.org/10.6084/m9.figshare.27919209",
        "release": "Official MSLesSeg train/test split preserved.",
    }
    write_json(dataset_dir / "dataset.json", dataset_json)

    splits, fold_report = grouped_splits(train_cases, args.folds, args.seed)
    write_json(args.splits_output / "splits_final.json", splits)
    write_json(
        args.splits_output / "split_report.json",
        {"seed": args.seed, "folds": fold_report, "unit_of_split": "patient"},
    )

    manifest_path = dataset_dir / "case_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case_id", "patient_id", "timepoint", "split", "source_folder"))
        writer.writeheader()
        for case in [*train_cases, *test_cases]:
            writer.writerow({**{key: case[key] for key in writer.fieldnames[:-1]}, "source_folder": case["folder"]})

    print(f"Prepared {len(train_cases)} training scans from {len({case['patient_id'] for case in train_cases})} patients.")
    print(f"Preserved {len(test_cases)} official test patients in {images_ts}.")
    print(f"Patient-grouped {args.folds}-fold splits: {args.splits_output / 'splits_final.json'}")


if __name__ == "__main__":
    main()
