import argparse
from pathlib import Path
import yaml
import nibabel as nib
import numpy as np
import torch

from src.data_preprocessing.dataset import BraTSDataset
from src.data_preprocessing.transforms import normalize_nonzero_zscore
from src.models.attention_unet import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = Path(args.case)
    ds = BraTSDataset([case], cfg["data"]["modalities"], cfg["data"]["label_suffix"])
    sample = ds[0]
    image = normalize_nonzero_zscore(sample["image"]).unsqueeze(0).to(device)

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        prediction = model(image).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    nib.save(nib.Nifti1Image(prediction, sample["affine"]), args.output)
    print(f"Saved class-map prediction to {args.output}")


if __name__ == "__main__":
    main()
