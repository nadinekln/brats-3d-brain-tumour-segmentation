from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset


class BraTSDataset(Dataset):
    """Loads one case per folder. File suffixes are supplied in the config."""

    def __init__(self, case_dirs, modality_suffixes, label_suffix):
        self.case_dirs = [Path(p) for p in case_dirs]
        self.modality_suffixes = modality_suffixes
        self.label_suffix = label_suffix

    def __len__(self):
        return len(self.case_dirs)

    @staticmethod
    def _load(path):
        return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

    def __getitem__(self, index):
        case_dir = self.case_dirs[index]
        case_id = case_dir.name
        modalities = []
        for suffix in self.modality_suffixes:
            path = case_dir / f"{case_id}{suffix}"
            if not path.exists():
                raise FileNotFoundError(f"Missing modality file: {path}")
            modalities.append(self._load(path))

        label_path = case_dir / f"{case_id}{self.label_suffix}"
        image = np.stack(modalities, axis=0)

        sample = {
            "image": torch.from_numpy(image),
            "case_id": case_id,
        }
        if label_path.exists():
            label_img = nib.load(str(label_path))
            label = np.asarray(label_img.get_fdata(), dtype=np.float32)
            if image.shape[1:] != label.shape:
                raise ValueError(f"Image/label shape mismatch in {case_id}: "
                                 f"{image.shape[1:]} vs {label.shape}")
            sample["label"] = torch.from_numpy(label.astype(np.int64))
            sample["affine"] = label_img.affine.astype(np.float32)
        else:
            # For inference-only cases, use the first modality's affine.
            first_modality = case_dir / f"{case_id}{self.modality_suffixes[0]}"
            sample["affine"] = nib.load(str(first_modality)).affine.astype(np.float32)
        return sample
