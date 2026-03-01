import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt


class BoundaryLoss(nn.Module):
    """
    Boundary Loss based on distance transform
    Works for binary segmentation
    """
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        """
        logits: [B, 1, H, W] (raw output, NOT sigmoid)
        targets: [B, 1, H, W] (0/1)
        """
        probs = torch.sigmoid(logits)

        # move to cpu for distance transform
        targets_np = targets.detach().cpu().numpy()

        distance_maps = []
        for b in range(targets_np.shape[0]):
            gt = targets_np[b, 0]

            posmask = gt.astype(bool)
            negmask = ~posmask

            dist_pos = distance_transform_edt(posmask)
            dist_neg = distance_transform_edt(negmask)

            dist = dist_pos + dist_neg
            distance_maps.append(dist)

        distance_maps = np.stack(distance_maps)
        distance_maps = torch.from_numpy(distance_maps).float().to(logits.device)

        # normalize
        distance_maps = distance_maps / (distance_maps.max() + 1e-6)

        boundary_loss = torch.mean(probs[:, 0] * distance_maps)

        return boundary_loss
