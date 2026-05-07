import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        intersection = (probs_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combina BCE + Dice — functioneaza bine pe date dezechilibrate (putine pixeli tumoare)."""
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_w = bce_weight
        self.dice_w = dice_weight

    def forward(self, logits, targets):
        return self.bce_w * self.bce(logits, targets) + self.dice_w * self.dice(logits, targets)


def dice_coefficient(pred_mask, true_mask, threshold=0.5, smooth=1.0):
    """Metrica Dice pentru evaluare (nu pentru training)."""
    pred = (pred_mask > threshold).float()
    pred_flat = pred.view(-1)
    true_flat = true_mask.view(-1)
    intersection = (pred_flat * true_flat).sum()
    return ((2.0 * intersection + smooth) / (pred_flat.sum() + true_flat.sum() + smooth)).item()


def iou_score(pred_mask, true_mask, threshold=0.5, smooth=1.0):
    """IoU (Intersection over Union) pentru evaluare."""
    pred = (pred_mask > threshold).float()
    pred_flat = pred.view(-1)
    true_flat = true_mask.view(-1)
    intersection = (pred_flat * true_flat).sum()
    union = pred_flat.sum() + true_flat.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()