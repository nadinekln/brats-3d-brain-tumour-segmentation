import argparse
from pathlib import Path
import random
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data_preprocessing.dataset import BraTSDataset
from src.data_preprocessing.transforms import normalize_nonzero_zscore, map_brats_regions
from src.models.attention_unet import build_model
from src.training.losses import DiceFocalLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if device_cfg == "auto" and torch.cuda.is_available()
                          else "cpu" if device_cfg == "auto" else device_cfg)

    root = Path(cfg["data"]["root"])
    case_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if len(case_dirs) < 2:
        raise RuntimeError(f"Expected at least two case folders under {root}")

    dataset = BraTSDataset(case_dirs, cfg["data"]["modalities"], cfg["data"]["label_suffix"])
    train_len = max(1, int(len(dataset) * float(cfg["data"]["train_split"])))
    val_len = len(dataset) - train_len
    if val_len == 0:
        train_len -= 1; val_len = 1
    train_set, val_set = random_split(
        dataset, [train_len, val_len],
        generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(train_set, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=cfg["data"]["num_workers"])
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=cfg["data"]["num_workers"])

    model = build_model(cfg).to(device)
    loss_cfg = cfg["loss"]
    criterion = DiceFocalLoss(loss_cfg["dice_weight"], loss_cfg["focal_weight"],
                              loss_cfg["focal_gamma"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"]
    )
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            images = torch.stack([normalize_nonzero_zscore(x) for x in batch["image"]]).to(device)
            labels = torch.stack([map_brats_regions(x) for x in batch["label"]]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                images = torch.stack([normalize_nonzero_zscore(x) for x in batch["image"]]).to(device)
                labels = torch.stack([map_brats_regions(x) for x in batch["label"]]).to(device)
                logits = model(images)
                val_losses.append(criterion(logits, labels).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch}: train={train_loss:.4f}, val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "config": cfg,
                        "epoch": epoch, "val_loss": val_loss},
                       output_dir / cfg["training"]["checkpoint_name"])

        import csv
        with open(output_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
            writer.writeheader(); writer.writerows(history)


if __name__ == "__main__":
    main()
