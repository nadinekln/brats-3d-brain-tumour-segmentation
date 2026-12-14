import torch


def normalize_nonzero_zscore(image: torch.Tensor) -> torch.Tensor:
    """Per-modality z-score normalization over non-zero voxels."""
    output = image.clone().float()
    for channel in range(output.shape[0]):
        volume = output[channel]
        mask = volume != 0
        if mask.any():
            values = volume[mask]
            mean = values.mean()
            std = values.std().clamp_min(1e-8)
            volume[mask] = (values - mean) / std
            volume[~mask] = 0
    return output


def map_brats_regions(label: torch.Tensor) -> torch.Tensor:
    """
    Convert common BraTS raw labels {0,1,2,4} into four mutually exclusive
    classes {0,1,2,3}. Confirm raw labels for your dataset release.
    """
    mapped = torch.zeros_like(label, dtype=torch.long)
    mapped[label == 1] = 1
    mapped[label == 2] = 2
    mapped[label == 4] = 3
    valid = (label == 0) | (label == 1) | (label == 2) | (label == 4)
    if not valid.all():
        unexpected = torch.unique(label[~valid]).tolist()
        raise ValueError(f"Unexpected raw label values: {unexpected}")
    return mapped


def to_one_hot_regions(class_map: torch.Tensor) -> torch.Tensor:
    """Return channels [background, class1, class2, class3]."""
    return torch.nn.functional.one_hot(class_map.long(), num_classes=4).movedim(-1, 0).float()


def tumour_regions_from_classes(class_map: torch.Tensor) -> torch.Tensor:
    """Return binary channels in order WT, TC, ET."""
    c1 = class_map == 1
    c2 = class_map == 2
    c3 = class_map == 3
    wt = c1 | c2 | c3
    tc = c1 | c3
    et = c3
    return torch.stack([wt, tc, et], dim=0).float()
