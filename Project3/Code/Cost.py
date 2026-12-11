import torch
import torch.nn as nn
import torch.nn.functional as F

class FBetaLoss(nn.Module):
    """Calculate dice loss"""
    def __init__(self, smooth: float = 1e-8, beta = 0.5):
        super(FBetaLoss, self).__init__()
        self.smooth = smooth
        self.b2 = beta*beta

    def forward(self, 
                inputs: torch.Tensor, 
                targets: torch.Tensor,
                weights = None) -> torch.Tensor:
        
        if weights is None:
            weights = torch.ones_like(targets) 
        probability = torch.sigmoid(inputs)

        Batch, Chan = probability.shape[:2]
        
        probability = probability.view(Batch, Chan , -1)
        weights = weights.view(Batch, Chan, -1)
        targets = targets.view(Batch, Chan, -1)
        assert(probability.shape == targets.shape)

        intersection = (1.0 + self.b2) * (weights * probability * targets).sum()    
        union = (weights * probability).sum() + self.b2*(weights * targets).sum() + self.smooth                        
        fbeta = (intersection + self.smooth) / union
        
        return 1.0 - fbeta

class BCE_FBetaLoss(nn.Module):
    """Compute objective loss: BCE loss + Dice loss. Equally weighted"""
    def __init__(self, alpha, F_kwargs: dict):
        super(BCE_FBetaLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.fbeta = FBetaLoss(**(F_kwargs or {}))
        assert 0.0 <= alpha <= 1.0
        self.alpha = alpha
        
    def forward(self, 
                logits: torch.Tensor,
                targets: torch.Tensor,
                weights=None) -> torch.Tensor:
        
        if weights is None:
            weights = torch.ones_like(targets) 
        assert(logits.shape == targets.shape)
        fbeta_loss = self.fbeta(logits, targets)
        bce_loss = torch.mean(self.bce(logits, targets) * weights)
        
        result = self.alpha*bce_loss + fbeta_loss*(1-self.alpha) 
        return result
    


class PerSpectrumTopKLoss(nn.Module):
    """
    Top-k BCE, selected per spectrum.
    Takes raw logits (no sigmoid in the model).

    inp, target: (batch, channels, length)
    k: percent of positions kept per spectrum (e.g. 10 -> hardest 10 %).
    """
    def __init__(self, k: float = 10.0, k_count: int | None = None):
        super().__init__()
        self.k = k
        self.k_count = k_count

    def forward(self, inp: torch.Tensor, target: torch.Tensor, weights=None) -> torch.Tensor:
        assert inp.shape == target.shape
        target = target.float()
        if weights is None:
            weights = torch.ones_like(target) 
        # Per-element loss, shape preserved: (B, C, L)
        loss = F.binary_cross_entropy_with_logits(
            inp, target, reduction="none"
        )

        # One row per spectrum: (B, C*L)
        loss = (loss * weights).flatten(start_dim=1)

        n = loss.shape[1]

        count = int(n * self.k / 100)
        count = max(1, min(count, n))   # never 0, never more than available

        # Hardest positions within each spectrum
        topk_vals, _ = torch.topk(loss, count, dim=1, sorted=False)

        # Mean per spectrum, then mean over the batch
        return topk_vals.mean(dim=1).mean()

class TopKFBetaLoss(nn.Module):
    def __init__(self, alpha=0.5, ce_kwargs=None, F_kwargs=None):
        super(TopKFBetaLoss, self).__init__()
        self.topk = PerSpectrumTopKLoss(**(ce_kwargs or {}))
        self.fb = FBetaLoss(**(F_kwargs or {}))
        
        assert 0.0 <= alpha <= 1.0
        self.alpha = alpha

    def forward(self, 
                logits: torch.Tensor,
                targets: torch.Tensor,
                weights=None) -> torch.Tensor:

        if weights is None:
            weights = torch.ones_like(targets) 

        fb_loss = self.fb(logits, targets, weights)
        topk_loss = self.topk(logits, targets, weights)
        
        result = self.alpha*topk_loss + fb_loss*(1-self.alpha) 
        return result