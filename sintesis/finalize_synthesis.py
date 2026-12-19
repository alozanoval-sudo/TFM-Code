#!/usr/bin/env python3
"""Keep MSRepaint edits only inside the labelled target-lesion mask.

MSRepaint resizes every input to its fixed working volume before returning to
the native grid. For acquisitions with few thick slices, that round-trip can
modify unrelated background voxels. This finalisation step creates the images
that are eligible for training: generated intensities inside the synthetic
mask, and the exact prepared input everywhere else.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
from scipy import ndimage


def same_grid(first: nib.spatialimages.SpatialImage, other: nib.spatialimages.SpatialImage) -> bool:
    return first.shape == other.shape and np.allclose(first.affine, other.affine)


def save(data: np.ndarray, reference: nib.spatialimages.SpatialImage, path) -> None:
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), reference.affine, reference.header.copy())
    image.set_data_dtype(np.float32)
    nib.save(image, str(path))


def local_intensity_calibration(source: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Map MSRepaint's normalized output to the local native intensity scale.

    The supplied inference code emits normalized intensities. Matching the
    median and interquartile range in a small non-lesion ring preserves the
    generated contrast while preventing an artificial intensity discontinuity
    when the lesion is composited into the original image.
    """
    ring = ndimage.binary_dilation(mask, iterations=3) & ~mask
    source_ring = source[ring & np.isfinite(source)]
    generated_ring = generated[ring & np.isfinite(generated)]
    if source_ring.size < 50 or generated_ring.size < 50:
        raise ValueError("Too few finite neighboring voxels for intensity calibration.")
    source_q25, source_q50, source_q75 = np.quantile(source_ring, (0.25, 0.50, 0.75))
    generated_q25, generated_q50, generated_q75 = np.quantile(generated_ring, (0.25, 0.50, 0.75))
    generated_iqr = generated_q75 - generated_q25
    if generated_iqr <= np.finfo(np.float32).eps:
        raise ValueError("Generated neighboring intensities have zero spread; cannot calibrate safely.")
    scale = (source_q75 - source_q25) / generated_iqr
    return (generated - generated_q50) * scale + source_q50
