"""Reproducible MS3SEG statistics, component metrics and training-log curves.

Runs on existing local predictions; does not change scans, masks or weights.
Per-case results stay in outputs and are not intended for public distribution.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

# Ejecutar desde el directorio de trabajo que contiene datasets/ y outputs/.
ROOT = Path.cwd()
DEPS = ROOT / 'tmp/tfm_analysis_deps'
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage, stats

OUT = ROOT / 'outputs/analisis_m4'
FIG = ROOT / 'TFM_COMPLETO/imagenes'
TEST = ROOT / 'datasets/nnUNet_test/MS3SEG_abWMH'
PRED = ROOT / 'outputs/nnUNet_predictions'
RESULT = ROOT / 'outputs/nnUNet_results'
TRAINER = 'nnUNetTrainerEarlyStopping__nnUNetPlans_5GB__2d'
MODELS = {
    'real': PRED / 'MS3SEG_abWMH_baseline_ensemble',
    'aumentado': PRED / 'MS3SEG_abWMH_imaginem_ensemble_comparison/imaginem_ensemble',
    'sintetico': PRED / 'MS3SEG_abWMH_synthetic_only_ensemble_comparison/synthetic_only_ensemble',
}
LABELS = {'real': 'Datos reales', 'aumentado': 'Reales + sintéticos', 'sintetico': 'Solo sintéticos'}
STRUCTURE = np.ones((3, 3, 3), dtype=np.uint8)


def load_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return {r['case_id']: r for r in csv.DictReader(f)}


def descriptive(values, seed=82341):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(10000, len(x)), replace=True).mean(axis=1)
    return {'n': len(x), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)),
            'median': float(np.median(x)), 'q1': float(np.quantile(x, .25)),
            'q3': float(np.quantile(x, .75)), 'ci95_mean': np.quantile(draws, [.025, .975]).tolist()}


def matching(reference, prediction, reference_components, reference_count):
    """Reference detection >=10%; predicted components with any overlap.

    This is not a one-to-one matching: one merged prediction can detect several
    reference components, and a reference component can overlap several outputs.
    """
    gt_sizes = np.bincount(reference_components.ravel(), minlength=reference_count + 1)
    overlap = np.bincount(reference_components[prediction].ravel(), minlength=reference_count + 1)
    detected = int(np.count_nonzero(overlap[1:] >= np.maximum(1, np.ceil(.1 * gt_sizes[1:]))))
    pred_labels, n_pred = ndimage.label(prediction, structure=STRUCTURE)
    pred_overlap = np.bincount(pred_labels[reference].ravel(), minlength=n_pred + 1)
    touching = int(np.count_nonzero(pred_overlap[1:] > 0))
    return {'reference_components': int(reference_count), 'detected_reference': detected,
            'sensitivity': detected / reference_count if reference_count else None,
            'predicted_components': int(n_pred), 'overlapping_predictions': touching,
            'prediction_overlap_fraction': touching / n_pred if n_pred else None,
            'false_positive_components': int(n_pred - touching)}


def external_analysis():
    rows = {name: load_csv(folder / 'metrics_per_case.csv') for name, folder in MODELS.items()}
    cases = sorted(rows['real'])
    if len(cases) != 100 or any(set(x) != set(cases) for x in rows.values()):
        raise ValueError('The three prediction sets must contain the same 100 cases.')
    records = []
    for i, case in enumerate(cases, 1):
        truth_img = nib.load(str(TEST / 'labelsTs' / f'{case}.nii.gz'))
        truth = np.asanyarray(truth_img.dataobj) > 0
        components, count = ndimage.label(truth, structure=STRUCTURE)
        record = {'case': case, 'models': {}}
        for name, folder in MODELS.items():
            image = nib.load(str(folder / f'{case}.nii.gz'))
            if image.shape != truth_img.shape or not np.allclose(image.affine, truth_img.affine, atol=1e-4):
                raise ValueError(f'Geometry mismatch for {case}, {name}')
            prediction = np.asanyarray(image.dataobj) > 0
            data = matching(truth, prediction, components, count)
            data['dice'] = float(rows[name][case]['dice'])
            data['voxel_precision'] = float(rows[name][case]['precision'])
            data['voxel_recall'] = float(rows[name][case]['recall'])
            record['models'][name] = data
        records.append(record)
        if i % 20 == 0:
            print(f'MS3SEG component analysis: {i}/100', flush=True)
    metrics = ('dice', 'voxel_precision', 'voxel_recall', 'sensitivity',
               'prediction_overlap_fraction', 'false_positive_components')
    summary = {}
    for name in MODELS:
        summary[name] = {m: descriptive([r['models'][name][m] if r['models'][name][m] is not None else np.nan
                                         for r in records]) for m in metrics}
        d = [r['models'][name] for r in records]
        summary[name]['pooled_component_sensitivity'] = sum(x['detected_reference'] for x in d) / sum(x['reference_components'] for x in d)
        summary[name]['total_reference_components'] = sum(x['reference_components'] for x in d)
        summary[name]['total_detected_reference'] = sum(x['detected_reference'] for x in d)
        summary[name]['total_false_positive_components'] = sum(x['false_positive_components'] for x in d)
    comparisons = []
    for metric in ('dice', 'sensitivity', 'prediction_overlap_fraction'):
        for first, second in (('aumentado', 'real'), ('sintetico', 'real'), ('sintetico', 'aumentado')):
            pairs = [(r['models'][first][metric], r['models'][second][metric]) for r in records]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            a, b = np.asarray(pairs, dtype=float).T
            diff = a - b
            test = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided', method='auto') if np.any(diff) else None
            comparisons.append({'metric': metric, 'first': first, 'second': second,
                                'difference': descriptive(diff), 'wilcoxon_p': float(test.pvalue) if test else 1.0,
                                'positive': int((diff > 0).sum()), 'negative': int((diff < 0).sum()),
                                'ties': int((diff == 0).sum())})
    # Holm family-wise correction over all 3 x 3 prespecified paired comparisons.
    order = sorted(range(len(comparisons)), key=lambda i: comparisons[i]['wilcoxon_p'])
    last = 0.0
    for rank, index in enumerate(order):
        last = min(1.0, max(last, (len(order) - rank) * comparisons[index]['wilcoxon_p']))
        comparisons[index]['holm_p'] = last
    return {'description': 'MS3SEG per-patient summaries; 10000 patient bootstrap resamples; paired two-sided Wilcoxon; Holm across nine comparisons.',
            'component_definition': '26-connected components in the native prediction/reference grid, no minimum size; reference detection >=10% overlap, predicted cluster counts as overlapping if >=1 reference voxel; not one-to-one.',
            'summary': summary, 'comparisons': comparisons, 'per_case': records}


def training_logs():
    result = {}
    for name in MODELS:
        result[name] = []
        for fold in range(5):
            dataset = (501 if name == 'real' else 520 + fold if name == 'aumentado' else 527 if fold == 0 else 528)
            paths = list(RESULT.glob(f'Dataset{dataset}_*/{TRAINER}/fold_{fold}'))
            if len(paths) != 1:
                raise ValueError(f'Missing or ambiguous result directory: {name} fold {fold}')
            folder = paths[0]
            logs = sorted(folder.glob('training_log*.txt'), key=lambda p: tuple(int(x) for x in re.findall(r'\d+', p.stem)))
            epochs, triggered = {}, []
            for path in logs:
                current = None
                for line in path.read_text(encoding='utf8', errors='replace').splitlines():
                    match = re.search(r': Epoch (\d+)\s*$', line)
                    if match:
                        current = int(match.group(1)); epochs.setdefault(current, {})
                    if current is None:
                        continue
                    for key in ('train_loss', 'val_loss'):
                        m = re.search(r': ' + key + r'\s+([-+0-9.eE]+)', line)
                        if m:
                            epochs[current][key] = float(m.group(1))
                    m = re.search(r': Pseudo dice \[(?:np\.float32\()?([-+0-9.eE]+)', line)
                    if m:
                        epochs[current]['pseudo_dice'] = float(m.group(1))
                    if 'EARLY STOPPING TRIGGERED' in line:
                        triggered.append(current)
            complete = {e: v for e, v in epochs.items() if 'train_loss' in v and 'val_loss' in v}
            if not complete:
                raise ValueError(f'No complete logged epochs: {name} fold {fold}')
            final = max(complete)
            result[name].append({'fold': fold, 'dataset': dataset, 'epochs_logged': len(complete),
                                 'last_epoch_index': final, 'epochs_completed': final + 1,
                                 'early_stopping': bool(triggered), 'early_stopping_epoch_index': triggered[-1] if triggered else None,
                                 'missing_epoch_indices': sorted(set(range(final + 1)) - set(complete)),
                                 'epochs': {str(k): v for k, v in sorted(complete.items())}})
    return result


def curves(result):
    colors = {'train_loss': '#0066a4', 'val_loss': '#dd6b20'}
    for name in MODELS:
        fig, axes_grid = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
        axes = axes_grid.ravel()
        for ax, item in zip(axes[:5], result[name]):
            epochs = item['epochs']; x = np.asarray([int(k) + 1 for k in epochs])
            for key, label in (('train_loss', 'Entrenamiento'), ('val_loss', 'Validación')):
                ax.plot(x, [epochs[str(i - 1)][key] for i in x], color=colors[key], lw=1.1, label=label)
            if item['early_stopping']:
                ax.axvline(item['early_stopping_epoch_index'] + 1, color='#ad274a', linestyle='--', lw=1)
            ax.set_title(f"Pliegue {item['fold']}")
            ax.set_xlabel('Época completada')
            ax.grid(alpha=.2)
        axes[0].set_ylabel('Función de pérdida')
        axes[3].set_ylabel('Función de pérdida')
        axes[5].axis('off')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(FIG / f'curvas_aprendizaje_{name}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)


def internal_summary():
    groups = []
    for fold in range(5):
        dataset = 527 if fold == 0 else 528
        folder = next(RESULT.glob(f'Dataset{dataset}_*/{TRAINER}/fold_{fold}/validation/summary.json'))
        data = json.loads(folder.read_text(encoding='utf8'))
        records = data['metric_per_case']
        values = [x['metrics']['1']['Dice'] for x in records]
        volumes = [x['metrics']['1']['n_ref'] / 1000 for x in records]
        groups.append({'fold': fold, 'count_scans': len(records), 'mean_dice': float(np.mean(values)),
                       'median_dice': float(np.median(values)), 'q1_dice': float(np.quantile(values,.25)),
                       'q3_dice': float(np.quantile(values,.75)), 'median_ref_ml': float(np.median(volumes)),
                       'min_dice': float(np.min(values)), 'max_dice': float(np.max(values)),
                       'num_below_02': int(np.sum(np.asarray(values)<.2))})
    external_path = PRED / 'MS3SEG_abWMH_synthetic_only_fold1/synthetic_only_fold1/metrics_per_case.csv'
    external = load_csv(external_path)
    return {'internal_folds': groups, 'fold1_ms3seg': descriptive([float(r['dice']) for r in external.values()])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    logs = training_logs()
    curves(logs)
    internal = internal_summary()
    external = external_analysis()
    for name, content in [('training_logs.json', logs), ('internal_folds.json', internal), ('external_statistics.json', external)]:
        (OUT / name).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf8')
    print('Analysis complete:', OUT)


if __name__ == '__main__':
    main()
