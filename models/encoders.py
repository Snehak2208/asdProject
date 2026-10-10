import torch
import torch.nn as nn
import torch.nn.functional as F

class Chomp1d(nn.Module):
    """
    Slices off the future padding to maintain causality in temporal convolutions.
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """
    A single dilated causal 1D convolutional block with residual connection.
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        # Causal padding is applied on the left, so we pad by (kernel_size - 1) * dilation
        # and then chomp the right side of length (kernel_size - 1) * dilation
        self.conv1 = nn.utils.weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                                   stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.utils.weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                                   stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.GELU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class SpatioTemporalDilatedTCN(nn.Module):
    """
    Spatio-Temporal Dilated TCN Encoder.
    Input: (B, T, J * 12) where J is number of joints and 12 is (pos, vel, acc, jerk).
    Output: (B, T, D_latent) representation.
    """
    def __init__(self, in_features, latent_dim=64, channels=[128, 128, 64], kernel_size=3, dropout=0.1):
        super(SpatioTemporalDilatedTCN, self).__init__()
        
        # Spatial Projection Layer: maps flat spatial features to encoder feature space
        self.spatial_proj = nn.Sequential(
            nn.Linear(in_features, channels[0]),
            nn.LayerNorm(channels[0]),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Temporal Conv Network
        layers = []
        num_levels = len(channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_c = channels[0] if i == 0 else channels[i-1]
            out_c = channels[i]
            # Padding size to ensure causality: (kernel_size - 1) * dilation
            padding = (kernel_size - 1) * dilation_size
            layers.append(
                TemporalBlock(in_c, out_c, kernel_size, stride=1, dilation=dilation_size,
                              padding=padding, dropout=dropout)
            )
            
        self.tcn = nn.Sequential(*layers)
        
        # Latent Projection Layer
        self.latent_proj = nn.Linear(channels[-1], latent_dim)

    def forward(self, x):
        # x: (B, T, J * 12)
        B, T, F = x.shape
        
        # 1. Spatial projection per frame
        x_proj = self.spatial_proj(x) # (B, T, channels[0])
        
        # 2. Reshape for PyTorch Conv1D (B, C, T)
        x_proj = x_proj.transpose(1, 2) # (B, channels[0], T)
        
        # 3. Apply Temporal Dilated causal convolutions
        x_tcn = self.tcn(x_proj) # (B, channels[-1], T)
        
        # 4. Reshape back to (B, T, channels[-1])
        x_tcn = x_tcn.transpose(1, 2) # (B, T, channels[-1])
        
        # 5. Project to latent space
        latent = self.latent_proj(x_tcn) # (B, T, D_latent)
        
        return latent
