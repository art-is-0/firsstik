import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FBetaLoss(nn.Module):
    """Calculate dice loss"""
    def __init__(self, smooth: float = 1e-8, beta = 0.5):
        super(FBetaLoss, self).__init__()
        self.smooth = smooth
        self.b2 = beta*beta

    def forward(self, 
                inputs: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        
        probability = F.sigmoid(inputs)

        Batch, Chan = probability.shape[:2]
        
        probability = probability.view(Batch, Chan , -1)
        targets = targets.view(Batch, Chan, -1)
        assert(probability.shape == targets.shape)

        intersection = (1.0 + self.b2) * (probability * targets).sum()    
        union = self.b2*probability.sum() + targets.sum() + self.smooth                        
        fbeta = (intersection + self.smooth) / union
        
        return 1.0 - fbeta

class BCE_FBetaLoss(nn.Module):
    """Compute objective loss: BCE loss + Dice loss. Equally weighted"""
    def __init__(self, F_kwargs: dict = {}):
        super(BCE_FBetaLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.fbeta = FBetaLoss(**F_kwargs)
        
    def forward(self, 
                logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
                
        assert(logits.shape == targets.shape)
        fbeta_loss = self.fbeta(logits, targets)
        bce_loss = self.bce(logits, targets)
        
        return (bce_loss + fbeta_loss) / 2