import torch
from torch import nn

class HyenaBlock(nn.Module):
    """A lightweight Hyena-like block (convolutional gating) suitable as an attention replacement.
    This is intentionally simple and stable for quick integration.
    """
    def __init__(self, dim, kernel_size=9, dropout=0.1):
        super().__init__()
        self.dim = dim
        pad = kernel_size // 2
        # depthwise conv to capture local & global context quickly
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size, padding=pad, groups=dim)
        self.pointwise = nn.Conv1d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        # initialization stability
        nn.init.xavier_uniform_(self.pointwise.weight)

    def forward(self, x):
        # x: (B, T, D)
        residual = x
        # conv expects (B, D, T)
        h = self.dw_conv(x.transpose(1,2))
        h = torch.relu(h)
        h = self.pointwise(h)
        h = h.transpose(1,2)  # (B, T, D)
        gate = torch.sigmoid(self.gate(x))
        out = x + gate * h
        out = self.norm(out)
        out = self.dropout(out)
        return out

class VisionEncoderViT(nn.Module):
    """A placeholder Vision Transformer encoder."""
    def __init__(self, pretrained=False, proj_dim=512):
        super().__init__()
        self.proj_dim = proj_dim
        self.encoder = nn.Identity()  # Replace with actual ViT implementation

    def forward(self, x):
        return self.encoder(x)
