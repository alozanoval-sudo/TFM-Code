"""Prepare registered, brain-extracted MSRepaint inputs for one case.

Registration functions adapted from the TFM pipeline; see README for inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def metric_evaluate(fixed, moving, fixed_mask, transform):
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
    method.SetMetricFixedMask(fixed_mask)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetInitialTransform(transform)
    return float(method.MetricEvaluate(fixed, moving))


def register_to_t1(fixed, moving, mask, destination):
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(mask)
    center = stats.GetCentroid(1)
    initial = sitk.Euler3DTransform(); initial.SetCenter(center)
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
    method.SetMetricFixedMask(mask)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(.08, 42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=.001,
        numberOfIterations=100, relaxationFactor=.5)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0]); method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(initial, inPlace=False)
    result = method.Execute(fixed, moving)
    rigid = result.GetBackTransform() if isinstance(result, sitk.CompositeTransform) else result
    displacement = float(np.linalg.norm(np.asarray(rigid.TransformPoint(center)) - np.asarray(center)))
    angles = np.degrees([rigid.GetAngleX(), rigid.GetAngleY(), rigid.GetAngleZ()])
    before = metric_evaluate(fixed, moving, mask, initial)
    after = metric_evaluate(fixed, moving, mask, result)
    if not np.isfinite([before, after, displacement, *angles]).all() or after >= before:
        raise ValueError(f'Registration did not improve full-resolution mutual information: {destination}')
    if displacement > 20 or np.max(np.abs(angles)) > 15:
        raise ValueError(f'Registration exceeds pilot QC bounds: {destination}')
    sitk.WriteTransform(rigid, str(destination))
    return rigid, {'negative_mutual_information_before': before,
                   'negative_mutual_information_after': after,
                   'center_displacement_mm': displacement,
                   'angles_degrees_xyz': [float(x) for x in angles],
                   'optimizer_stop': method.GetOptimizerStopConditionDescription(),
                   'transform_direction': 'T1 physical coordinates to moving modality coordinates'}


def register_healthy(donor_path, healthy_path, native_mask_path, transform_path):
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    fixed = sitk.ReadImage(str(donor_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(healthy_path), sitk.sitkFloat32)
    moving_mask = sitk.Cast(sitk.ReadImage(str(native_mask_path)) > 0, sitk.sitkUInt8)
    fixed_mask = sitk.Cast(sitk.BinaryFillhole(fixed != 0), sitk.sitkUInt8)
    moving = sitk.Mask(moving, moving_mask)
    initializer = sitk.CenteredTransformInitializer(sitk.Cast(fixed_mask, sitk.sitkFloat32),
                   sitk.Cast(moving_mask, sitk.sitkFloat32), sitk.Euler3DTransform(),
                   sitk.CenteredTransformInitializerFilter.MOMENTS)

    def optimize(initial, iterations):
        method = sitk.ImageRegistrationMethod()
        method.SetMetricAsMattesMutualInformation(32)
        method.SetMetricSamplingStrategy(method.RANDOM)
        method.SetMetricSamplingPercentage(.15, seed=20261119)
        method.SetMetricFixedMask(fixed_mask)
        method.SetMetricMovingMask(moving_mask)
        method.SetInterpolator(sitk.sitkLinear)
        method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=.002,
                         numberOfIterations=iterations, relaxationFactor=.5, gradientMagnitudeTolerance=1e-6)
        method.SetOptimizerScalesFromPhysicalShift()
        method.SetShrinkFactorsPerLevel([4, 2, 1])
        method.SetSmoothingSigmasPerLevel([2, 1, 0])
        method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        method.SetInitialTransform(initial, inPlace=False)
        transform = method.Execute(fixed, moving)
        warped = sitk.Resample(moving_mask, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        overlap = sitk.LabelOverlapMeasuresImageFilter(); overlap.Execute(fixed_mask, warped)
        return transform, float(overlap.GetDiceCoefficient()), method.GetOptimizerStopConditionDescription()

    rigid, rigid_dice, rigid_stop = optimize(initializer, 80)
    rigid_core = sitk.Euler3DTransform(initializer)
    affine = sitk.AffineTransform(3)
    volume_scale = (float(sitk.GetArrayViewFromImage(moving_mask).sum()) /
                    float(sitk.GetArrayViewFromImage(fixed_mask).sum())) ** (1/3)
    affine.SetCenter(rigid_core.GetCenter())
    affine.SetMatrix((np.reshape(rigid_core.GetMatrix(), (3, 3)) * volume_scale).ravel().tolist())
    affine.SetTranslation(rigid_core.GetTranslation())
    # MP2RAGE and clinical T1 can have different contrast/intensity biases.
    # First align the extracted brain envelopes; do not accept an MI solution
    # that shrinks the healthy brain into only a subset of the donor brain.
    fixed_distance = sitk.Clamp(sitk.SignedMaurerDistanceMap(fixed_mask, squaredDistance=False,
                               useImageSpacing=True), lowerBound=-20, upperBound=20)
    moving_distance = sitk.Clamp(sitk.SignedMaurerDistanceMap(moving_mask, squaredDistance=False,
                                useImageSpacing=True), lowerBound=-20, upperBound=20)
    shape_method = sitk.ImageRegistrationMethod()
    shape_method.SetMetricAsMeanSquares()
    shape_method.SetMetricSamplingStrategy(shape_method.RANDOM)
    shape_method.SetMetricSamplingPercentage(.15, seed=20261119)
    shape_method.SetInterpolator(sitk.sitkLinear)
    shape_method.SetOptimizerAsRegularStepGradientDescent(learningRate=1, minStep=.002,
                             numberOfIterations=200, relaxationFactor=.5)
    shape_method.SetOptimizerScalesFromPhysicalShift()
    shape_method.SetShrinkFactorsPerLevel([4, 2, 1])
    shape_method.SetSmoothingSigmasPerLevel([2, 1, 0])
    shape_method.SetInitialTransform(affine, inPlace=False)
    shape_fit = shape_method.Execute(fixed_distance, moving_distance)
    warped_shape = sitk.Resample(moving_mask, fixed, shape_fit, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    overlap = sitk.LabelOverlapMeasuresImageFilter(); overlap.Execute(fixed_mask, warped_shape)
    shape_dice = float(overlap.GetDiceCoefficient())
    shape_core = sitk.AffineTransform(shape_fit.GetBackTransform())
    fitted, affine_dice, affine_stop = optimize(shape_core, 80)
    fitted_core = sitk.AffineTransform(fitted.GetBackTransform())
    determinant = float(np.linalg.det(np.reshape(fitted_core.GetMatrix(), (3, 3))))
    shape_det = float(np.linalg.det(np.reshape(shape_core.GetMatrix(), (3, 3))))
    candidates = [(rigid_dice, "rigid_MI", rigid)]
    if .5 <= shape_det <= 1.55:
        candidates.append((shape_dice, "affine_brain_envelope", shape_fit))
    if .5 <= determinant <= 1.55:
        candidates.append((affine_dice, "affine_MI", fitted))
    dice, selected, chosen = max(candidates, key=lambda item: item[0])
    print(f"Registration QC: rigid Dice {rigid_dice:.3f}; envelope {shape_dice:.3f}; affine MI {affine_dice:.3f}; selected {selected}", flush=True)
    if dice < .85:
        raise ValueError(f"Brain alignment failed QC: Dice {dice:.3f}")
    sitk.WriteTransform(chosen, str(transform_path))
    return chosen, fixed, moving_mask, {"brain_mask_dice": dice, "rigid_dice": rigid_dice,
             "affine_dice": affine_dice, "affine_determinant": determinant,
             "envelope_dice": shape_dice, "envelope_determinant": shape_det,
             "selected": selected, "rigid_stop": rigid_stop, "affine_stop": affine_stop,
             "transform_direction": "Sampling transform: donor/fixed physical points to healthy/moving physical points"}


def same_grid(first, second):
    return first.shape == second.shape and np.allclose(first.affine, second.affine, atol=1e-4)


def save(data, reference, destination, dtype):
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, reference.header.copy())
    image.set_data_dtype(dtype)
    nib.save(image, str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('t1', 't2', 'flair', 'brain-mask', 'donor-t1', 'donor-labels', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    for path in (args.t1, args.t2, args.flair, args.brain_mask, args.donor_t1, args.donor_labels):
        if not path.is_file():
            raise FileNotFoundError(path)
    t1 = nib.load(str(args.t1))
    mask_image = nib.load(str(args.brain_mask))
    donor = nib.load(str(args.donor_t1))
    labels = nib.load(str(args.donor_labels))
    if not same_grid(t1, mask_image) or not same_grid(donor, labels):
        raise ValueError('Brain mask or donor labels do not match their T1 geometry')
    brain = np.asanyarray(mask_image.dataobj) > 0
    native_t1 = np.asarray(t1.dataobj, dtype=np.float32)
    label_data = np.asanyarray(labels.dataobj)
    if not brain.any() or not np.isfinite(native_t1).all():
        raise ValueError('Invalid T1 or empty brain mask')
    if set(np.unique(label_data)) != {0, 1, 2}:
        raise ValueError('Donor mask must contain labels 0, 1 and 2 only')
    coords = np.where(brain)
    slices = tuple(slice(max(0, int(x.min()) - 8), min(brain.shape[i], int(x.max()) + 9))
                   for i, x in enumerate(coords))
    if any(s.stop - s.start > maximum for s, maximum in zip(slices, (192, 224, 192))):
        raise ValueError('Brain crop exceeds the MSRepaint working volume')
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.output / 'input'
    qc = args.output / 'qc'
    inputs.mkdir()
    qc.mkdir()
    cropped = t1.slicer[slices]
    brain_crop = brain[slices]
    save(np.where(brain_crop, native_t1[slices], 0), cropped, inputs / 'T1.nii.gz', np.float32)
    save(brain_crop, cropped, qc / 'brain_mask.nii.gz', np.uint8)
    full_fixed = sitk.ReadImage(str(args.t1), sitk.sitkFloat32)
    full_mask = sitk.Cast(sitk.ReadImage(str(args.brain_mask)) > 0, sitk.sitkUInt8)
    fixed = sitk.ReadImage(str(inputs / 'T1.nii.gz'), sitk.sitkFloat32)
    for name, path in (('T2', args.t2), ('FLAIR', args.flair)):
        moving = sitk.ReadImage(str(path), sitk.sitkFloat32)
        rigid, _ = register_to_t1(full_fixed, moving, full_mask, qc / f't1_to_{name.lower()}.tfm')
        warped = sitk.Resample(moving, fixed, rigid, sitk.sitkLinear, 0, sitk.sitkFloat32)
        data = sitk.GetArrayFromImage(warped).transpose(2, 1, 0)
        if not np.isfinite(data).all():
            raise ValueError(f'Non-finite {name} image')
        save(np.where(brain_crop, data, 0), cropped, inputs / f'{name}.nii.gz', np.float32)
    donor_data = np.asanyarray(donor.dataobj)
    if not np.isfinite(donor_data).all():
        raise ValueError('Non-finite donor T1')
    donor_brain = ndimage.binary_fill_holes(donor_data != 0)
    if not donor_brain.any():
        raise ValueError('Empty donor T1')
    donor_brain_path = qc / 'donor_brain_mask.nii.gz'
    save(donor_brain, donor, donor_brain_path, np.uint8)
    transform, _, _, _ = register_healthy(inputs / 'T1.nii.gz', args.donor_t1,
                                           donor_brain_path, qc / 'healthy_to_donor.tfm')
    donor_labels = sitk.ReadImage(str(args.donor_labels), sitk.sitkUInt8)
    moved = sitk.Resample(donor_labels, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    moved_data = sitk.GetArrayFromImage(moved).transpose(2, 1, 0)
    lesion = np.isin(moved_data, (1, 2))
    if not np.any(moved_data == 1) or not np.any(moved_data == 2):
        raise ValueError('A donor label disappeared during resampling')
    if np.any(lesion & ~brain_crop):
        raise ValueError('Lesions extend outside the extracted healthy brain')
    for name in ('T1', 'T2', 'FLAIR'):
        data = np.asanyarray(nib.load(str(inputs / f'{name}.nii.gz')).dataobj)
        if not np.isfinite(data[lesion]).all() or np.any(data[lesion] == 0):
            raise ValueError(f'{name} does not cover the whole lesion mask')
    voxel_ml = abs(float(np.linalg.det(cropped.affine[:3, :3]))) / 1000
    donor_voxel_ml = abs(float(np.linalg.det(labels.affine[:3, :3]))) / 1000
    for label in (1, 2):
        ratio = (np.count_nonzero(moved_data == label) * voxel_ml /
                 (np.count_nonzero(label_data == label) * donor_voxel_ml))
        if not 0.4 <= ratio <= 2.0:
            raise ValueError(f'Unacceptable volume change for donor label {label}: {ratio:.3f}')
    save(moved_data, cropped, inputs / 'lesion_labels_1_old_2_new.nii.gz', np.uint8)
    save(lesion, cropped, inputs / 'lesion_mask.nii.gz', np.uint8)
    print(f'Prepared MSRepaint inputs: {inputs}. Inspect alignment before synthesis.')


if __name__ == '__main__':
    main()


