"""Run MSRepaint in three planes and compose its output inside a lesion mask.

Run inside an environment where the upstream msrepaint package is installed.
The diffusion and fusion checkpoints are provided separately.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from finalize_synthesis import local_intensity_calibration, same_grid, save

MODALITIES = ('T1', 'T2', 'FLAIR')
PLANES = ('axial', 'coronal', 'sagittal')


def run(command):
    print(subprocess.list2cmdline([str(value) for value in command]), flush=True)
    subprocess.run([str(value) for value in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Directory containing T1, T2, FLAIR and lesion_mask NIfTI files')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--diffusion-weights', type=Path, required=True)
    parser.add_argument('--fusion-weights', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    inputs = {name: args.input / f'{name}.nii.gz' for name in MODALITIES}
    mask_path = args.input / 'lesion_mask.nii.gz'
    for path in (*inputs.values(), mask_path, args.diffusion_weights, args.fusion_weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    if any(',' in str(path.resolve()) for path in (args.output, *inputs.values())):
        raise ValueError('Paths cannot contain commas: MSRepaint uses comma-separated fusion paths')
    reference = nib.load(str(inputs['T1']))
    mask_image = nib.load(str(mask_path))
    mask_data = np.asanyarray(mask_image.dataobj)
    if not same_grid(reference, mask_image) or not set(np.unique(mask_data)).issubset({0, 1}) or not np.any(mask_data):
        raise ValueError('Lesion mask must be nonempty, binary and aligned with T1')
    mask = mask_data > 0
    for name in MODALITIES:
        image = nib.load(str(inputs[name]))
        if not same_grid(reference, image) or not np.isfinite(np.asanyarray(image.dataobj)).all():
            raise ValueError(f'{name} has invalid geometry or intensities')
    args.output.mkdir(parents=True, exist_ok=True)
    planes_dir = args.output / 'planes'
    planes_dir.mkdir()
    predictions = {name: [] for name in MODALITIES}
    for plane in PLANES:
        paths = {name: planes_dir / f'{name}_{plane}.nii.gz' for name in MODALITIES}
        command = [sys.executable, '-u', '-m', 'msrepaint.test_volume_mc', '--gpu_id', args.gpu]
        for name in MODALITIES:
            warm_start = inputs[name] if plane == 'axial' else predictions[name][0]
            command += ['--input_fpath', inputs[name], '--input_synthetic_fpath', warm_start,
                        '--output_fpath', paths[name]]
        command += ['--lesion_mask_fpath', mask_path, '--task', '1', '--inference_plane', plane,
                    '--permute_id', '0', '--flip_id', '0', '--pretrained_model', args.diffusion_weights]
        run(command)
        for name in MODALITIES:
            generated = nib.load(str(paths[name]))
            if not same_grid(reference, generated):
                raise ValueError(f'Unexpected {name} geometry after {plane} synthesis')
            predictions[name].append(paths[name])
    for name in MODALITIES:
        fused_path = args.output / f'{name}_lesionsynth.nii.gz'
        run([sys.executable, '-u', '-m', 'msrepaint.fusion', '--gpu_id', args.gpu,
             '--image_paths', ','.join(str(p.resolve()) for p in predictions[name]),
             '--out_path', fused_path, '--pretrained_fusion', args.fusion_weights])
        source = nib.load(str(inputs[name]))
        generated = nib.load(str(fused_path))
        if not same_grid(source, generated):
            raise ValueError(f'Unexpected {name} fusion geometry')
        original = np.asanyarray(source.dataobj, dtype=np.float32)
        output = np.asanyarray(generated.dataobj, dtype=np.float32)
        calibrated = local_intensity_calibration(original, output, mask)
        combined = np.where(mask, calibrated, original)
        if not np.isfinite(combined).all() or not np.array_equal(combined[~mask], original[~mask]):
            raise ValueError(f'{name} failed composition validation')
        if not np.any(np.abs(combined[mask] - original[mask]) > 1e-5):
            raise ValueError(f'{name} did not change inside the lesion mask')
        save(combined, source, args.output / f'{name}_lesionsynth_composited.nii.gz')
    shutil.copyfile(mask_path, args.output / 'lesion_mask.nii.gz')
    print('Synthesis complete. Inspect the images and mask before training.')


if __name__ == '__main__':
    main()
