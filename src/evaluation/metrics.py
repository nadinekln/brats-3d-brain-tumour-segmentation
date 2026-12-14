import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_score(prediction, target, eps=1e-8):
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    denominator = prediction.sum() + target.sum()
    if denominator == 0:
        return float("nan")
    return float((2.0 * np.logical_and(prediction, target).sum() + eps) /
                 (denominator + eps))


def hd95(prediction, target, voxel_spacing=(1.0, 1.0, 1.0)):
    """Symmetric 95th-percentile surface distance in mm if spacing is mm."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return float("nan")

    pred_surface = prediction ^ binary_erosion(prediction)
    target_surface = target ^ binary_erosion(target)
    dt_target = distance_transform_edt(~target_surface, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred_surface, sampling=voxel_spacing)
    distances = np.concatenate([dt_target[pred_surface], dt_pred[target_surface]])
    return float(np.percentile(distances, 95))


def regions_from_label_map(class_map):
    c1 = class_map == 1
    c2 = class_map == 2
    c3 = class_map == 3
    return {
        "WT": c1 | c2 | c3,
        "TC": c1 | c3,
        "ET": c3,
    }
