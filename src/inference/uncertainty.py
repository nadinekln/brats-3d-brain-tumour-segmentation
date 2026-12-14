import argparse
from pathlib import Path
import yaml
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from src.data_preprocessing.dataset import BraTSDataset
from src.data_preprocessing.transforms import normalize_nonzero_zscore
from src.models.attention_unet import build_model


def enable_dropout_only(model):
    """Keep BatchNorm/etc. in eval mode while enabling Dropout modules."""
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--passes", type=int, default=20)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = BraTSDataset([Path(args.case)], cfg["data"]["modalities"], cfg["data"]["label_suffix"])
    sample = ds[0]
    image = normalize_nonzero_zscore(sample["image"]).unsqueeze(0).to(device)

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    enable_dropout_only(model)

    probability_samples = []
    with torch.no_grad():
        for _ in range(args.passes):
            probability_samples.append(torch.softmax(model(image), dim=1))
    stacked = torch.stack(probability_samples, dim=0)
    # Mean predictive entropy across class probabilities, voxel by voxel.
    mean_probability = stacked.mean(dim=0).clamp_min(1e-8)
    entropy = -(mean_probability * mean_probability.log()).sum(dim=1)[0]
    entropy = entropy.cpu().numpy().astype(np.float32)

    nib.save(nib.Nifti1Image(entropy, sample["affine"]), args.output)
    print(f"Saved predictive entropy map to {args.output}")
    print("Check that the model has active dropout layers; otherwise MC Dropout is not informative.")


if __name__ == "__main__":
    main()
