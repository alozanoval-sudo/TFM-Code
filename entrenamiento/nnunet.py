"""Preprocess, train and predict with nnU-Net in the supplied Docker image.

Workspace layout: datasets/nnUNet_raw, datasets/nnUNet_preprocessed and
outputs/nnUNet_results. Commands stream their output to the current console.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / 'config' / 'nnUNetPlans_5GB.json'
TRAINER = 'nnUNetTrainerEarlyStopping'
IMAGE = 'tfm-nnunet:2.8.1-es'


def unique_dataset(parent, dataset_id):
    matches = list(parent.glob(f'Dataset{dataset_id:03d}_*'))
    if len(matches) != 1:
        raise ValueError(f'Expected one dataset {dataset_id} in {parent}; found {len(matches)}')
    return matches[0]


def docker(workspace, command, gpu=False, extra_mounts=()):
    args = ['docker', 'run', '--rm', '--shm-size=8g']
    if gpu:
        args += ['--gpus', 'all']
    args += ['-e', 'nnUNet_n_proc_DA=2', '-e', 'nnUNet_compile=false',
             '-v', f'{workspace}:/workspace']
    for source, target in extra_mounts:
        args += ['-v', f'{source}:{target}:ro']
    args += [IMAGE, *map(str, command)]
    print(subprocess.list2cmdline(args), flush=True)
    subprocess.run(args, check=True)


def preprocess(workspace, dataset_id):
    raw = unique_dataset(workspace / 'datasets/nnUNet_raw', dataset_id)
    split_file = raw / 'splits_final.json'
    if not split_file.is_file():
        raise FileNotFoundError(f'Missing patient-level splits: {split_file}')
    docker(workspace, ['nnUNetv2_extract_fingerprint', '-d', dataset_id, '-np', 1,
                       '--verify_dataset_integrity'])
    preprocessed = workspace / 'datasets/nnUNet_preprocessed' / raw.name
    preprocessed.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding='utf8'))
    plan['dataset_name'] = raw.name
    target_plan = preprocessed / 'nnUNetPlans_5GB.json'
    target_splits = preprocessed / 'splits_final.json'
    raw_dataset = raw / 'dataset.json'
    target_dataset = preprocessed / 'dataset.json'
    if not raw_dataset.is_file():
        raise FileNotFoundError(f'Missing dataset metadata: {raw_dataset}')
    expected_splits = json.loads(split_file.read_text(encoding='utf8'))
    if target_plan.exists() and json.loads(target_plan.read_text(encoding='utf8')) != plan:
        raise ValueError('Existing plan differs; refusing overwrite')
    if target_splits.exists() and json.loads(target_splits.read_text(encoding='utf8')) != expected_splits:
        raise ValueError('Existing splits differ; refusing overwrite')
    if target_dataset.exists() and json.loads(target_dataset.read_text(encoding='utf8')) != json.loads(raw_dataset.read_text(encoding='utf8')):
        raise ValueError('Existing dataset metadata differs; refusing overwrite')
    target_plan.write_text(json.dumps(plan, indent=2), encoding='utf8')
    if not target_splits.exists():
        shutil.copyfile(split_file, target_splits)
    if not target_dataset.exists():
        shutil.copyfile(raw_dataset, target_dataset)
    docker(workspace, ['nnUNetv2_preprocess', '-d', dataset_id, '-plans_name',
                       'nnUNetPlans_5GB', '-c', '2d', '-np', 1])


def train(workspace, dataset_id, fold, resume):
    raw = unique_dataset(workspace / 'datasets/nnUNet_raw', dataset_id)
    result = (workspace / 'outputs/nnUNet_results' / raw.name /
              f'{TRAINER}__nnUNetPlans_5GB__2d' / f'fold_{fold}')
    present = any((result / name).exists() for name in ('checkpoint_best.pth', 'checkpoint_latest.pth', 'checkpoint_final.pth'))
    if present and not resume:
        raise FileExistsError('A checkpoint already exists; choose an empty dataset/fold or explicitly use --resume')
    if resume and not (result / 'checkpoint_latest.pth').is_file():
        raise FileNotFoundError('Resume requires checkpoint_latest.pth in the selected fold')
    args = ['python', '/opt/tfm/train_with_frequent_checkpoints.py', dataset_id, '2d', fold,
            '-tr', TRAINER, '-p', 'nnUNetPlans_5GB', '--val_best']
    if resume:
        args.append('--c')
    docker(workspace, args, gpu=True,
           extra_mounts=[(HERE / 'train_with_frequent_checkpoints.py', '/opt/tfm/train_with_frequent_checkpoints.py')])


def container_path(workspace, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError(f'Path must be inside workspace: {resolved}')
    return '/workspace/' + resolved.relative_to(workspace).as_posix()


def predict(workspace, dataset_id, inputs, output):
    if not inputs.is_dir() or not list(inputs.glob('*_0000.nii.gz')):
        raise FileNotFoundError('Input folder has no nnU-Net FLAIR channel files')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new empty prediction directory')
    docker(workspace, ['nnUNetv2_predict', '-i', container_path(workspace, inputs), '-o',
                       container_path(workspace, output), '-d', dataset_id, '-c', '2d',
                       '-tr', TRAINER, '-p', 'nnUNetPlans_5GB', '-f', '0', '1', '2', '3', '4',
                       '-chk', 'checkpoint_best.pth', '-npp', '1', '-nps', '1'], gpu=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--dataset', type=int, required=True)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('preprocess')
    training = actions.add_parser('train')
    training.add_argument('--fold', type=int, choices=range(5), required=True)
    training.add_argument('--resume', action='store_true')
    prediction = actions.add_parser('predict')
    prediction.add_argument('--input', type=Path, required=True)
    prediction.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not workspace.is_dir() or not (workspace / 'datasets/nnUNet_raw').is_dir():
        raise FileNotFoundError('Workspace must contain datasets/nnUNet_raw')
    if args.action == 'preprocess':
        preprocess(workspace, args.dataset)
    elif args.action == 'train':
        train(workspace, args.dataset, args.fold, args.resume)
    else:
        predict(workspace, args.dataset, args.input, args.output)


if __name__ == '__main__':
    main()
