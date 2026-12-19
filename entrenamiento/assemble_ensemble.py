"""Stage five compatible nnU-Net folds in one inference-only dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

TRAINER = 'nnUNetTrainerEarlyStopping__nnUNetPlans_5GB__2d'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='Workspace outputs/nnUNet_results')
    parser.add_argument('--dataset-name', required=True, help='Unused inference dataset name, e.g. Dataset993_Ensemble')
    parser.add_argument('--models', type=Path, nargs=5, required=True,
                        help='Five trainer directories, one per fold in order 0 to 4')
    args = parser.parse_args()
    if not re.fullmatch(r'Dataset\d{3}_[A-Za-z0-9_]+', args.dataset_name):
        raise ValueError('Dataset name must be DatasetNNN_Name')
    if not args.results.is_dir():
        raise FileNotFoundError(args.results)
    dataset_id = args.dataset_name[7:10]
    results = args.results.resolve()
    search_dirs = [results]
    if results.name == 'nnUNet_results' and results.parent.name == 'outputs':
        workspace = results.parent.parent
        search_dirs += [workspace / 'datasets/nnUNet_raw', workspace / 'datasets/nnUNet_preprocessed']
    for folder in search_dirs:
        if list(folder.glob(f'Dataset{dataset_id}_*')):
            raise FileExistsError(f'Inference dataset ID already exists in {folder}')
    plans = []
    datasets = []
    checkpoints = []
    for fold, model in enumerate(args.models):
        plans.append(json.loads((model / 'plans.json').read_text(encoding='utf8')))
        datasets.append(json.loads((model / 'dataset.json').read_text(encoding='utf8')))
        path = model / f'fold_{fold}' / 'checkpoint_best.pth'
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        checkpoints.append(path)
    reference = {key: value for key, value in plans[0].items() if key != 'dataset_name'}
    channels = datasets[0].get('channel_names')
    labels = datasets[0].get('labels')
    for plan, data in zip(plans, datasets):
        if {key: value for key, value in plan.items() if key != 'dataset_name'} != reference:
            raise ValueError('Model plans are not compatible')
        if data.get('channel_names') != channels or data.get('labels') != labels or data.get('file_ending') != '.nii.gz':
            raise ValueError('Model channels, labels or file types are not compatible')
    output = results / args.dataset_name / TRAINER
    output.mkdir(parents=True)
    plans[0]['dataset_name'] = args.dataset_name
    (output / 'plans.json').write_text(json.dumps(plans[0], indent=2), encoding='utf8')
    (output / 'dataset.json').write_text(json.dumps(datasets[0], indent=2), encoding='utf8')
    for fold, source in enumerate(checkpoints):
        dest = output / f'fold_{fold}' / 'checkpoint_best.pth'
        dest.parent.mkdir()
        shutil.copyfile(source, dest)
        if sha256(source) != sha256(dest):
            raise IOError(f'Checkpoint copy failed verification: fold {fold}')
        print(f'Copied and verified fold {fold}', flush=True)
    print(f'Inference ensemble ready: {output}')


if __name__ == '__main__':
    main()
