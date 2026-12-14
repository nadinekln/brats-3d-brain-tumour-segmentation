import argparse, csv
from pathlib import Path
import yaml
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data_preprocessing.dataset import BraTSDataset
from src.data_preprocessing.transforms import normalize_nonzero_zscore, map_brats_regions
from src.models.attention_unet import build_model
from src.evaluation.metrics import dice_score, hd95, regions_from_label_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device","auto") == "auto"
                          else "cpu" if cfg.get("device","auto") == "auto" else cfg["device"])

    root = Path(cfg["data"]["root"])
    case_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    dataset = BraTSDataset(case_dirs, cfg["data"]["modalities"], cfg["data"]["label_suffix"])
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = build_model(cfg).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            image = normalize_nonzero_zscore(batch["image"][0]).unsqueeze(0).to(device)
            target = map_brats_regions(batch["label"][0]).cpu().numpy()
            prediction = model(image).argmax(dim=1)[0].cpu().numpy()
            affine = batch["affine"][0].numpy()
            spacing = tuple(float(x) for x in nib.affines.voxel_sizes(affine))
            pred_regions = regions_from_label_map(prediction)
            true_regions = regions_from_label_map(target)
            row = {"case_id": batch["case_id"][0]}
            for region in ["WT", "TC", "ET"]:
                row[f"{region}_dice"] = dice_score(pred_regions[region], true_regions[region])
                row[f"{region}_hd95_mm"] = hd95(pred_regions[region], true_regions[region], spacing)
            rows.append(row)

    output = Path("results/metrics.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case_id","WT_dice","TC_dice","ET_dice","WT_hd95_mm","TC_hd95_mm","ET_hd95_mm"]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print(f"Saved metrics to {output}. Confirm that the evaluated cases are your held-out test set.")


if __name__ == "__main__":
    main()
