"""Plot one axial FLAIR slice with a reference and three prediction masks."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np


def load(path):
    image = nib.as_closest_canonical(nib.load(str(path)))
    return image, np.asanyarray(image.dataobj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('flair', 'reference', 'baseline', 'augmented', 'synthetic', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--slice', type=int, required=True, help='Zero-based axial index after RAS orientation')
    args = parser.parse_args()
    image, flair = load(args.flair)
    paths = (args.reference, args.baseline, args.augmented, args.synthetic)
    arrays = []
    for path in paths:
        candidate, data = load(path)
        if candidate.shape != image.shape or not np.allclose(candidate.affine, image.affine, atol=1e-4):
            raise ValueError(f'Geometry differs from FLAIR: {path}')
        if not set(np.unique(data)).issubset({0, 1}):
            raise ValueError(f'Mask must be binary: {path}')
        arrays.append(data > 0)
    if not 0 <= args.slice < flair.shape[2]:
        raise ValueError('Slice index outside volume')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing figure')
    sl = flair[:, :, args.slice]
    positive = sl[np.isfinite(sl) & (sl > 0)]
    if positive.size == 0:
        raise ValueError('Empty FLAIR slice')
    low, high = np.percentile(positive, [1, 99])
    occupied = np.argwhere(np.isfinite(sl) & (sl > low))
    lo = np.maximum(occupied.min(axis=0) - 5, 0)
    hi = np.minimum(occupied.max(axis=0) + 6, sl.shape)
    bounds = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
    sl = sl[bounds]
    reference = arrays[0][:, :, args.slice][bounds]
    fig, grid = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    axes = grid.ravel()
    titles = ('FLAIR', 'Máscara de referencia', 'Referencia real', 'Datos reales + ImaginEM', 'Solo sintético')
    for ax, title in zip(axes, titles):
        ax.imshow(np.rot90(sl), cmap='gray', vmin=low, vmax=high, interpolation='nearest')
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    overlay = np.zeros((*reference.shape, 4), dtype=float)
    overlay[reference] = (0.25, 0.75, 1, 0.8)
    axes[1].imshow(np.rot90(overlay), interpolation='nearest')
    for ax, pred in zip(axes[2:], arrays[1:]):
        predicted = pred[:, :, args.slice][bounds]
        overlay = np.zeros((*reference.shape, 4), dtype=float)
        overlay[reference & predicted] = (0.15, 0.9, 0.35, 0.85)
        overlay[~reference & predicted] = (1, 0.12, 0.8, 0.9)
        overlay[reference & ~predicted] = (1, 0.65, 0.05, 0.95)
        ax.imshow(np.rot90(overlay), interpolation='nearest')
    axes[5].axis('off')
    handles = [Patch(color='#40bfff', label='Referencia'), Patch(color='#26e659', label='Coincidencia'),
               Patch(color='#ff1fcc', label='Falso positivo'), Patch(color='#ffa60d', label='Falso negativo')]
    axes[5].legend(handles=handles, loc='center', frameon=False, fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'Figure saved: {args.output}')


if __name__ == '__main__':
    main()
