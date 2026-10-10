import torch
import torch.nn as nn

class CounterfactualLoss(nn.Module):
    """
    Counterfactual Loss for C-ERCT framework.
    Encourages high matched mass (non-dustbin transport plan values) for matched interaction tracks,
    and penalizes alignment (forces mass to the dustbin) for counterfactual (cross-session or time-shifted) tracks.
    """
    def __init__(self, margin=0.5):
        super(CounterfactualLoss, self).__init__()
        self.margin = margin

    def forward(self, P_true, P_cf_cross, P_cf_shift, P_cf_rev=None):
        """
        P_true: (B, T+1, T+1) - Transport plan of matched child-therapist tracks (A -> B)
        P_cf_cross: (B, T+1, T+1) - Transport plan of cross-session pairs
        P_cf_shift: (B, T+1, T+1) - Transport plan of time-shifted pairs
        P_cf_rev: (B, T+1, T+1) - Optional role-reversed transport plan (B -> A)
        """
        T = P_true.shape[1] - 1
        
        # 1. Total matched mass (non-dustbin entries)
        mass_true = P_true[:, :T, :T].sum(dim=(1, 2)) # (B,)
        mass_cf_cross = P_cf_cross[:, :T, :T].sum(dim=(1, 2)) # (B,)
        mass_cf_shift = P_cf_shift[:, :T, :T].sum(dim=(1, 2)) # (B,)
        
        # 2. Loss computation
        # Genuine imitation should exhibit high alignment mass
        loss_true = torch.mean((1.0 - mass_true) ** 2)
        
        # Spurious alignment (cross-session and time-shifted) should decouple to dustbin
        loss_cf = 0.5 * (torch.mean(mass_cf_cross ** 2) + torch.mean(mass_cf_shift ** 2))
        
        # If role-reversed plan is provided, ensure asymmetric causal dominance (therapist leads child)
        if P_cf_rev is not None:
            mass_cf_rev = P_cf_rev[:, :T, :T].sum(dim=(1, 2))
            loss_cf += 0.5 * torch.mean(torch.clamp(mass_cf_rev - mass_true + self.margin, min=0.0) ** 2)
            
        return loss_true + loss_cf

def pearson_correlation_loss(pred, target, eps=1e-8):
    """
    Differentiable Pearson Correlation Loss: L_corr = 1 - r(pred, target).
    Minimizing L_corr directly maximizes linear correlation r between predictions and targets.
    """
    pred_mean = torch.mean(pred)
    target_mean = torch.mean(target)
    
    pred_diff = pred - pred_mean
    target_diff = target - target_mean
    
    cov = torch.sum(pred_diff * target_diff)
    pred_var = torch.sum(pred_diff ** 2)
    target_var = torch.sum(target_diff ** 2)
    
    r = cov / (torch.sqrt(pred_var * target_var) + eps)
    r = torch.clamp(r, -1.0, 1.0)
    loss = 1.0 - r
    return loss, r

class CERCTLoss(nn.Module):
    """
    Total C-ERCT loss incorporating ADOS regression (Huber Loss),
    Counterfactual Loss for causal OT alignment, and Direct Pearson Correlation Loss.
    """
    def __init__(self, huber_delta=1.0, cf_weight=0.1, corr_weight=1.0):
        super(CERCTLoss, self).__init__()
        self.huber_loss = nn.HuberLoss(delta=huber_delta)
        self.cf_loss = CounterfactualLoss()
        self.cf_weight = cf_weight
        self.corr_weight = corr_weight

    def forward(self, pred_ados, target_ados, P_true, P_cf_cross, P_cf_shift, P_cf_rev=None):
        # 1. Huber Loss for ADOS regression
        reg_loss = self.huber_loss(pred_ados, target_ados)
        
        # 2. Counterfactual Loss for OT alignment (cross-session, time-shifted, role-reversed)
        cf_val = self.cf_loss(P_true, P_cf_cross, P_cf_shift, P_cf_rev=P_cf_rev)
        
        # 3. Pearson Correlation Loss
        if pred_ados.size(0) > 1 and torch.var(target_ados) > 1e-4:
            corr_loss, _ = pearson_correlation_loss(pred_ados, target_ados)
        else:
            corr_loss = torch.tensor(0.0, device=pred_ados.device)
        
        # Combined loss
        total_loss = reg_loss + self.cf_weight * cf_val + self.corr_weight * corr_loss
        
        return total_loss, reg_loss, cf_val, corr_loss
