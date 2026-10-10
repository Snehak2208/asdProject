import torch
import torch.nn as nn
import torch.nn.functional as F

class LogDomainSinkhornOT(nn.Module):
    """
    Differentiable Log-Domain Sinkhorn Optimal Transport Layer.
    Includes:
      - Causal lag masking: only allowing matches where child_t - therapist_t is in [tau_min, tau_max]
      - Augmented (T+1) x (T+1) dustbin/null-state row and column with threshold cost 'null_cost'
    """
    def __init__(self, epsilon=0.1, num_iters=50, tau_min=5, tau_max=60, null_cost=0.5):
        super(LogDomainSinkhornOT, self).__init__()
        self.epsilon = epsilon
        self.num_iters = num_iters
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.null_cost = null_cost

    def _compute_cost_matrix(self, X_A, X_B):
        """
        Compute squared Euclidean distance cost matrix between A and B.
        X_A: (B, T, D) - Therapist features
        X_B: (B, T, D) - Child features
        Returns: (B, T, T) cost matrix
        """
        # Distance = ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x^T y
        X_A_sq = torch.sum(X_A ** 2, dim=-1, keepdim=True) # (B, T, 1)
        X_B_sq = torch.sum(X_B ** 2, dim=-1, keepdim=True).transpose(1, 2) # (B, 1, T)
        XY = torch.bmm(X_A, X_B.transpose(1, 2)) # (B, T, T)
        
        # Add epsilon to prevent negative distances due to numerical precision
        C = F.relu(X_A_sq + X_B_sq - 2.0 * XY)
        return C

    def forward(self, X_A, X_B):
        """
        X_A: (B, T, D) - Therapist features
        X_B: (B, T, D) - Child features
        Returns:
          P: (B, T+1, T+1) transport plan
          C_aug: (B, T+1, T+1) augmented cost matrix
          C: (B, T, T) unmasked base squared Euclidean distance matrix
        """
        B, T, D = X_A.shape
        device = X_A.device

        # 1. Compute baseline cost matrix C (B, T, T)
        C = self._compute_cost_matrix(X_A, X_B)

        # 2. Causal lag masking (Therapist -> Child)
        # Therapist frame index: i (row), Child frame index: j (column)
        # Response lag: delay = j - i
        # We only allow delay in [tau_min, tau_max].
        grid_i = torch.arange(T, device=device).unsqueeze(1) # (T, 1)
        grid_j = torch.arange(T, device=device).unsqueeze(0) # (1, T)
        delay = grid_j - grid_i # (T, T)
        
        # Mask is True for forbidden entries
        mask = (delay < self.tau_min) | (delay > self.tau_max)
        
        # Set forbidden entries to a very large cost
        # (Using a large finite cost like 1e9 rather than inf to prevent NaN gradients)
        C_masked = C.clone()
        C_masked = C_masked.masked_fill(mask.unsqueeze(0), 1e9)

        # 3. Build augmented cost matrix C_aug of size (B, T+1, T+1)
        C_aug = torch.zeros(B, T + 1, T + 1, device=device)
        C_aug[:, :T, :T] = C_masked
        C_aug[:, :T, T] = self.null_cost # Row dustbin cost
        C_aug[:, T, :T] = self.null_cost # Column dustbin cost
        C_aug[:, T, T] = 0.0 # Dustbin to dustbin cost

        # 4. Define log-marginals log_a and log_b (B, T+1)
        # a = [1/T, 1/T, ..., 1/T, 1]
        # b = [1/T, 1/T, ..., 1/T, 1]
        a = torch.ones(T + 1, device=device) / T
        a[T] = 1.0
        log_a = torch.log(a).unsqueeze(0).repeat(B, 1) # (B, T+1)
        
        b = torch.ones(T + 1, device=device) / T
        b[T] = 1.0
        log_b = torch.log(b).unsqueeze(0).repeat(B, 1) # (B, T+1)

        # 5. Entropic scaling kernel K in log-domain: K_ij = -C_aug_ij / epsilon
        K = -C_aug / self.epsilon # (B, T+1, T+1)

        # 6. Stable Log-Domain Sinkhorn Iterations
        u = torch.zeros(B, T + 1, device=device) # (B, T+1)
        v = torch.zeros(B, T + 1, device=device) # (B, T+1)

        for _ in range(self.num_iters):
            # u_i = log_a_i - logsumexp_j(v_j + K_ij)
            u = log_a - torch.logsumexp(v.unsqueeze(1) + K, dim=2)
            # v_j = log_b_j - logsumexp_i(u_i + K_ij)
            v = log_b - torch.logsumexp(u.unsqueeze(2) + K, dim=1)

        # 7. Compute final transport plan P
        log_P = u.unsqueeze(2) + v.unsqueeze(1) + K # (B, T+1, T+1)
        P = torch.exp(log_P)

        return P, C_aug, C
