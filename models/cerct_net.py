import torch
import torch.nn as nn
from .encoders import SpatioTemporalDilatedTCN
from .transport import LogDomainSinkhornOT

class CERCTNet(nn.Module):
    """
    Complete Counterfactual Emergent-Role Causal Transport (C-ERCT) Network.
    Integrates Spatio-Temporal Dilated TCN encoders, Log-Domain Sinkhorn OT layers,
    interpretable marker extraction, and the ADOS-2 regression head.
    """
    def __init__(self, in_features, latent_dim=64, channels=[128, 128, 64], 
                 kernel_size=3, dropout=0.1, epsilon=0.1, num_iters=50, 
                 tau_min=5, tau_max=60, null_cost=0.5):
        super(CERCTNet, self).__init__()
        
        # Encoders for Therapist (Track A) and Child (Track B)
        self.encoder_therapist = SpatioTemporalDilatedTCN(
            in_features, latent_dim, channels, kernel_size, dropout
        )
        self.encoder_child = SpatioTemporalDilatedTCN(
            in_features, latent_dim, channels, kernel_size, dropout
        )
        
        # Causal Transport Layers
        # Direction 1: Therapist (A) -> Child (B)
        self.ot_A_to_B = LogDomainSinkhornOT(
            epsilon=epsilon, num_iters=num_iters, 
            tau_min=tau_min, tau_max=tau_max, null_cost=null_cost
        )
        # Direction 2: Child (B) -> Therapist (A)
        self.ot_B_to_A = LogDomainSinkhornOT(
            epsilon=epsilon, num_iters=num_iters, 
            tau_min=tau_min, tau_max=tau_max, null_cost=null_cost
        )
        
        # ADOS-2 Regression Head (Hybrid: 4 markers + pooled child/therapist representations)
        reg_in_dim = 4 + 2 * latent_dim
        self.regression_head = nn.Sequential(
            nn.BatchNorm1d(reg_in_dim),
            nn.Linear(reg_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )
        # Initialize bias to empirical dataset median (~6.0 for Comparison Score 1-10) to accelerate convergence
        nn.init.constant_(self.regression_head[-1].bias, 6.0)
        
    def _extract_markers(self, P_AB, P_BA, C_base):
        """
        Extracts four clinically interpretable markers from the transport plans:
        1. Mean Latency: Avg causal response delay (t_B - t_A) of matches.
        2. Non-response Ratio: Fraction of child frames mapped to dustbin.
        3. Role Asymmetry: Difference in interaction responsiveness between A->B and B->A.
        4. Movement Discrepancy: Avg transport cost of matched representation frames.
        """
        B, Tp1, _ = P_AB.shape
        T = Tp1 - 1
        device = P_AB.device
        
        # Non-dustbin matched plans
        P_AB_matched = P_AB[:, :T, :T] # (B, T, T)
        P_BA_matched = P_BA[:, :T, :T] # (B, T, T)
        
        # Grid delays for latency
        grid_i = torch.arange(T, device=device).unsqueeze(1) # (T, 1)
        grid_j = torch.arange(T, device=device).unsqueeze(0) # (1, T)
        delay = (grid_j - grid_i).float() # (T, T)
        
        eps = 1e-6
        
        # --- 1. Mean Latency (for Therapist -> Child response) ---
        sum_P_AB = P_AB_matched.sum(dim=(1, 2)) # (B,)
        weighted_delay = (P_AB_matched * delay.unsqueeze(0)).sum(dim=(1, 2)) # (B,)
        mean_latency = weighted_delay / (sum_P_AB + eps) # (B,)
        
        # --- 2. Non-response Ratio (Child frames mapped to therapist dustbin) ---
        # Child marginal is b_j = 1/T for j <= T.
        # Mass of child frame j in dustbin row T+1 is P_AB[T, j].
        # Sum of child dustbin entries:
        non_response_mass = P_AB[:, T, :T].sum(dim=1) # (B,)
        non_response_ratio = non_response_mass / (1.0 + eps) # child marginal sum is 1.0
        
        # --- 3. Role Asymmetry (Difference in response mass: child responsiveness vs therapist responsiveness) ---
        sum_P_BA = P_BA_matched.sum(dim=(1, 2)) # (B,)
        role_asymmetry = sum_P_AB - sum_P_BA # (B,)
        
        # --- 4. Movement Discrepancy (Average representation distance of matches) ---
        # C_base is the unmasked (B, T, T) squared Euclidean feature distance matrix
        weighted_cost = (P_AB_matched * C_base).sum(dim=(1, 2)) # (B,)
        movement_discrepancy = weighted_cost / (sum_P_AB + eps) # (B,)
        
        # Stack into feature vector
        markers = torch.stack([
            mean_latency,
            non_response_ratio,
            role_asymmetry,
            movement_discrepancy
        ], dim=1) # (B, 4)
        
        return markers

    def forward_representations(self, child_features, therapist_features):
        """
        Encode raw movement features to latent space.
        """
        # child_features: (B, T, F), therapist_features: (B, T, F)
        Z_child = self.encoder_child(child_features) # (B, T, D_latent)
        Z_therapist = self.encoder_therapist(therapist_features) # (B, T, D_latent)
        return Z_child, Z_therapist

    def forward_transport(self, Z_child, Z_therapist):
        """
        Computes Sinkhorn optimal transport plans in both directions.
        Direction A_to_B: Therapist (source) -> Child (responder)
        Direction B_to_A: Child (source) -> Therapist (responder)
        """
        P_AB, C_AB, C_base = self.ot_A_to_B(Z_therapist, Z_child)
        P_BA, _, _ = self.ot_B_to_A(Z_child, Z_therapist)
        return P_AB, P_BA, C_AB, C_base

    def predict_ados(self, markers, Z_child, Z_therapist):
        """
        Combines the 4 interpretable causal markers with globally pooled
        temporal representations from both child and therapist TCN encoders.
        """
        pool_child = Z_child.mean(dim=1) # (B, D_latent)
        pool_therapist = Z_therapist.mean(dim=1) # (B, D_latent)
        hybrid_feats = torch.cat([markers, pool_child, pool_therapist], dim=-1) # (B, 4 + 2*D_latent)
        return self.regression_head(hybrid_feats).squeeze(-1)

    def forward(self, child_features, therapist_features):
        """
        Runs the full C-ERCT pipeline:
        1. Encode trajectories to latent representations
        2. Compute Sinkhorn causal transport plans
        3. Extract the 4 clinical markers
        4. Predict ADOS-2 score using Hybrid feature head
        """
        # 1. Encoders
        Z_child, Z_therapist = self.forward_representations(child_features, therapist_features)
        
        # 2. Causal transport plans
        P_AB, P_BA, C_AB, C_base = self.forward_transport(Z_child, Z_therapist)
        
        # 3. Marker extraction
        markers = self._extract_markers(P_AB, P_BA, C_base) # (B, 4)
        
        # 4. Predict ADOS-2 score via Hybrid representation
        pred_ados = self.predict_ados(markers, Z_child, Z_therapist) # (B,)
        
        return pred_ados, markers, P_AB
