"""Cross-entropy plus soft Dice over the core voxels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SegmentationLoss(nn.Module):
    """Cross-entropy plus a soft Dice term per foreground class.

    The Dice terms balance the rare foreground classes, so the cross-entropy
    is unweighted.

    Parameters
    ----------
    eps : float
        Smoothing term of the Dice ratio.
    """

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor, core: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the loss.

        Parameters
        ----------
        logits : torch.Tensor
            Class scores ``(N, 3, D, H, W)``, as ``UNet3D`` returns them.
        labels : torch.Tensor
            Vortex and shear-layer masks, ``(N, 2, D, H, W)``, never both set at
            one voxel.
        core : torch.Tensor
            Bool mask of the voxels that count, ``(N, D, H, W)``.

        Returns
        -------
        torch.Tensor
            Scalar, the sum of the three terms.
        torch.Tensor
            The terms for logging, detached, ``(3,)``: cross-entropy, then ``1 -
            Dice`` for vortex and for shear layer.
        """
        target = (
            labels[:, 0] + 2 * labels[:, 1]
        ).long()  # 0 none, 1 vortex, 2 shear layer
        n_core = core.sum().clamp(min=1)
        ce = (
            F.cross_entropy(logits, target, reduction="none") * core
        ).sum() / n_core

        # Dice sums over the whole batch: a single random patch may hold no
        # labelled voxel.
        p = logits.softmax(1) * core[:, None]
        y = F.one_hot(target, 3).movedim(-1, 1) * core[:, None]
        dims = (0, 2, 3, 4)
        dice = (2 * (p * y).sum(dims) + self.eps) / (
            p.sum(dims) + y.sum(dims) + self.eps
        )
        terms = torch.stack([ce, *(1 - dice[1:])])
        return terms.sum(), terms.detach()
