"""Build a portable nnU-Net dataset from real and synthetic NIfTI files.

CSV columns: case_id,kind,flair,t1,t2,mask. Paths may be absolute or relative
to the CSV. 'kind' is 'real' or 'synthetic'. Original real-patient splits are
read from prepare_mslesseg.py and are never inferred from the test set.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np


def load_manifest(path):
    with path.open(newline='', encoding='utf8') as stream:
        rows = list(csv.DictReader(stream))
    required = {'case_id', 'kind', 'flair', 't1', 't2', 'mask'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'Manifest must contain columns {sorted(required)}')
    cases = {}
    for row in rows:
        case = row['case_id']
        if not re.fullmatch(r'[A-Za-z0-9_]+', case) or case in cases:
            raise ValueError(f'Invalid or repeated case ID: {case}')
        if row['kind'] not in ('real', 'synthetic'):
            raise ValueError(f'Invalid case kind for {case}')
        files = {}
        for key in ('flair', 't1', 't2', 'mask'):
            if not row[key]:
                raise ValueError(f'Missing {key} for {case}')
            p = Path(row[key])
            files[key] = (p if p.is_absolute() else path.parent / p).resolve()
            if not files[key].is_file():
                raise FileNotFoundError(files[key])
        cases[case] = {'kind': row['kind'], 'files': files}
    return cases


def validate_case(case, files):
    reference = nib.load(str(files['flair']))
    if len(reference.shape) != 3:
        raise ValueError(f'{case}: expected 3D images')
    for name, path in files.items():
        image = nib.load(str(path))
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4):
            raise ValueError(f'{case}: {name} has a different spatial grid')
        data = np.asanyarray(image.dataobj)
        if not np.isfinite(data).all():
            raise ValueError(f'{case}: non-finite {name}')
        if name == 'mask' and not set(np.unique(data)).issubset({0, 1}):
            raise ValueError(f'{case}: lesion mask is not binary')


def build_splits(original, cases, mode, fold):
    real = {key for key, value in cases.items() if value['kind'] == 'real'}
    synthetic = {key for key, value in cases.items() if value['kind'] == 'synthetic'}
    if len(original) != 5 or not real:
        raise ValueError('Expected five original real-patient splits and at least one real case')
    if mode != 'real' and not synthetic:
        raise ValueError('This mode requires synthetic cases')
    if mode == 'real' and synthetic:
        raise ValueError('Real-only mode must not include synthetic cases')
    if mode == 'augmented' and fold is None:
        raise ValueError('Augmented mode requires --fold; use a separate dataset per fold')
    if mode != 'augmented' and fold is not None:
        raise ValueError('--fold is only applicable to augmented mode')
    result = []
    for index, split in enumerate(original):
        train, val = set(split['train']), set(split['val'])
        if train & val or train | val != real:
            raise ValueError(f'Original fold {index} does not match the real-case manifest')
        if {c.split('_T')[0] for c in train} & {c.split('_T')[0] for c in val}:
            raise ValueError(f'Real patient appears in both groups of fold {index}')
        if mode == 'synthetic-only':
            train = synthetic
        elif mode == 'augmented' and index == fold:
            train = train | synthetic
        result.append({'train': sorted(train), 'val': sorted(val)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--real-splits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New DatasetNNN_Name folder in nnUNet_raw')
    parser.add_argument('--mode', choices=('real', 'augmented', 'synthetic-only'), required=True)
    parser.add_argument('--fold', type=int, choices=range(5))
    args = parser.parse_args()
    if not re.fullmatch(r'Dataset\d{3}_[A-Za-z0-9_]+', args.output.name):
        raise ValueError('Output folder must be named DatasetNNN_Name')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new empty dataset directory')
    cases = load_manifest(args.manifest.resolve())
    original = json.loads(args.real_splits.read_text(encoding='utf8'))
    splits = build_splits(original, cases, args.mode, args.fold)
    for case, record in cases.items():
        validate_case(case, record['files'])
    images = args.output / 'imagesTr'
    labels = args.output / 'labelsTr'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir()
    for case, record in sorted(cases.items()):
        for channel, name in enumerate(('flair', 't1', 't2')):
            shutil.copyfile(record['files'][name], images / f'{case}_{channel:04d}.nii.gz')
        shutil.copyfile(record['files']['mask'], labels / f'{case}.nii.gz')
    dataset = {'channel_names': {'0': 'FLAIR', '1': 'T1', '2': 'T2'},
               'labels': {'background': 0, 'lesion': 1}, 'numTraining': len(cases),
               'file_ending': '.nii.gz'}
    (args.output / 'dataset.json').write_text(json.dumps(dataset, indent=2), encoding='utf8')
    (args.output / 'splits_final.json').write_text(json.dumps(splits, indent=2), encoding='utf8')
    print(f'Prepared {len(cases)} cases: {args.output}')
    print('Copy splits_final.json into the corresponding nnUNet_preprocessed dataset directory.')


if __name__ == '__main__':
    main()
