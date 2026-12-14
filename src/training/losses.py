import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """Combined multiclass soft Dice loss and focal loss."""

    def __init__(self, dice_weight=1.0, focal_weight=1.0, gamma=2.0, eps=1e-5):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.gamma = gamma
        self.eps = eps

    def forward(self, logits, target):
        # logits: [B,C,D,H,W], target: [B,D,H,W] with integer classes
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=logits.shape[1]).movedim(-1, 1).float()

        dims = (0, 2, 3, 4)
        intersection = (probs * one_hot).sum(dims)
        denominator = probs.sum(dims) + one_hot.sum(dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.eps) /
                           (denominator + self.eps)).mean()

        log_probs = F.log_softmax(logits, dim=1)
        ce = F.nll_loss(log_probs, target.long(), reduction="none")
        pt = torch.exp(-ce)
        focal_loss = (((1.0 - pt) ** self.gamma) * ce).mean()

        return self.dice_weight * dice_loss + self.focal_weight * focal_loss
