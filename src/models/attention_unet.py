import torch.nn as nn
from monai.networks.nets import AttentionUnet


def build_model(config):
    """Build a MONAI 3D Attention U-Net from YAML model settings."""
    model_cfg = config["model"]
    return AttentionUnet(
        spatial_dims=3,
        in_channels=int(model_cfg["in_channels"]),
        out_channels=int(model_cfg["out_channels"]),
        channels=tuple(model_cfg["channels"]),
        strides=tuple(model_cfg["strides"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
