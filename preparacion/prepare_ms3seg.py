"""Prepare the independent MS3SEG test set for the MSLesSeg nnU-Net ensemble.

Inputs are kept separate from the abWMH reference masks. The masks are used
for post-inference evaluation; nnUNetv2_predict receives imagesTs alone. The
TFM's MS3SEG evaluation was exploratory because its results were inspected.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np


CHANNELS = (
    ("0000", "FLAIR_brain"),
    ("0001", "T1WI_reg"),
    ("0002", "T2WI_reg"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, required=True,
                        help="MS_100_patient_registered directory")
    parser.add_argument("--masks-root", type=Path, required=True,
                        help="MS_100_patient_masks/abWMH_Masks directory")
    parser.add_argument("--destination", type=Path, required=True,
                        help="New derived nnU-Net test directory")
    return parser.parse_args()


def load_checked(path: Path, reference: nib.Nifti1Image | None = None) -> nib.Nifti1Image:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D image, got {image.shape}: {path}")
    if reference is not None:
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4):
            raise ValueError(f"Geometry differs from FLAIR for {path}")
    return image


def write_masked_image(source: nib.Nifti1Image, brain_mask: np.ndarray, destination: Path) -> None:
    data = np.asanyarray(source.dataobj, dtype=np.float32) * brain_mask
    header = source.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(data, source.affine, header), str(destination))


def prepare_case(case_id: str, images_root: Path, masks_root: Path, images_out: Path, labels_out: Path) -> dict:
    case_dir = images_root / case_id
    flair = load_checked(case_dir / f"{case_id}_FLAIR_brain.nii.gz")
    brain = load_checked(case_dir / f"{case_id}_brain_mask.nii.gz", flair)
    brain_data = (np.asanyarray(brain.dataobj) > 0).astype(np.float32)

    # MSLesSeg training images are brain-extracted. FLAIR_brain is supplied by
    # MS3SEG; T1 and T2 are registered but not skull-stripped, so mask them here.
    flair_out = images_out / f"MS3SEG_{case_id}_0000.nii.gz"
    shutil.copy2(case_dir / f"{case_id}_FLAIR_brain.nii.gz", flair_out)
    for channel, modality in CHANNELS[1:]:
        source = load_checked(case_dir / f"{case_id}_{modality}.nii.gz", flair)
        write_masked_image(source, brain_data, images_out / f"MS3SEG_{case_id}_{channel}.nii.gz")

    lesion = load_checked(masks_root / case_id / f"{case_id}_abWMH_Mask.nii.gz", flair)
    lesion_data = (np.asanyarray(lesion.dataobj) > 0).astype(np.uint8)
    header = lesion.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(lesion_data, lesion.affine, header), str(labels_out / f"MS3SEG_{case_id}.nii.gz"))

    return {
        "case_id": f"MS3SEG_{case_id}",
        "source_patient": case_id,
        "lesion_voxels": int(lesion_data.sum()),
        "shape": list(flair.shape),
        "spacing_mm": [float(value) for value in flair.header.get_zooms()[:3]],
    }


def main() -> None:
    args = parse_args()
    images_root = args.images_root.resolve()
    masks_root = args.masks_root.resolve()
    destination = args.destination.resolve()
    if not images_root.is_dir() or not masks_root.is_dir():
        raise NotADirectoryError("Both --images-root and --masks-root must exist")

    case_ids = sorted(path.name for path in images_root.iterdir() if path.is_dir() and path.name.isdigit())
    if len(case_ids) != 100 or case_ids != [f"{number:03d}" for number in range(1, 101)]:
        raise ValueError(f"Expected patients 001..100, found {len(case_ids)} cases")

    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Destination exists and is not empty: {destination}")

    images_out = destination / "imagesTs"
    labels_out = destination / "labelsTs"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    manifest = [prepare_case(case_id, images_root, masks_root, images_out, labels_out) for case_id in case_ids]

    with (destination / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "dataset": "MS3SEG",
            "reference_label": "abWMH",
            "channels": {"0000": "FLAIR_brain", "0001": "T1WI_reg × brain_mask", "0002": "T2WI_reg × brain_mask"},
            "labels_are_for_evaluation_only": True,
            "cases": manifest,
        }, handle, indent=2)

    print(f"Prepared {len(manifest)} MS3SEG test cases in {destination}")
    print(f"Input images: {len(list(images_out.glob('*.nii.gz')))} (expected 300)")
    print(f"Reference masks: {len(list(labels_out.glob('*.nii.gz')))} (expected 100; not used for prediction)")


if __name__ == "__main__":
    main()
