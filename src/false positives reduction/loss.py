import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELogitLoss(nn.Module):
    def __init__(self, label_smoothing, reduction):
        super().__init__()
        if not 0 <= label_smoothing < 0.5:
            raise ValueError("label smoothing must be between 0 and 0.5")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction might be mean, sum or none; got {reduction}")
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        inputs = inputs.view(-1).float()
        targets = targets.view(-1).float()
        if self.label_smoothing > 0.0:
            eps = self.label_smoothing
            targets = targets * (1-eps) + eps/2
        return F.binary_cross_entropy_with_logits(inputs, targets, reduction=self.reduction)


class AuxSegLoss(nn.Module):
    def __init__(self, dice_weight, smooth=1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, seg_logits, seg):
        seg_logits = seg_logits.float()
        nodule, ignore = seg[:, :1].float(), seg[:, 1:].float()
        size = seg_logits.shape[2:]
        if nodule.shape[2:] != size:
            nodule = F.adaptive_avg_pool3d(nodule, size)
            ignore = F.adaptive_max_pool3d(ignore, size)
        weight = 1 - ignore

        bce = F.binary_cross_entropy_with_logits(seg_logits, nodule, reduction="none")
        bce = (bce * weight).sum() / weight.sum().clamp_min(1.0)

        foreground = nodule * weight
        if foreground.sum() < 1e-6:
            return bce

        p = torch.sigmoid(seg_logits) * weight
        inter = (p * foreground).sum()
        dice = 1 - (2 * inter + self.smooth) / (p.sum() + foreground.sum() + self.smooth)
        return bce + self.dice_weight * dice


class TotalLoss(nn.Module):
    def __init__(self, seg_weight, dice_weight, label_smoothing):
        super().__init__()
        self.seg_weight = seg_weight
        self.cls_loss = BCELogitLoss(label_smoothing, reduction="mean")
        self.seg_loss = AuxSegLoss(dice_weight)

    def forward(self, logits, labels, seg_logits=None, seg=None):
        l_cls = self.cls_loss(logits, labels)
        if self.seg_weight > 0 and seg_logits is not None:
            l_seg = self.seg_loss(seg_logits, seg)
        else:
            l_seg = torch.zeros((), device=logits.device)
        return l_cls + self.seg_weight * l_seg, l_cls, l_seg

