"""
EDSR-DCSA: EDSR with Dual Channel-Spatial Attention for SISR.
Paper: 基于双通道-空间注意力机制的轻量化图像超分辨率重建算法
"""
import torch
import torch.nn as nn
import math


class ChannelAttention(nn.Module):
    """CA: GAP + GMP → Shared MLP (r=16) → Sigmoid"""
    def __init__(self, channels=64, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        mid = channels // reduction
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )

    def forward(self, x):
        avg_out = self.mlp(self.gap(x))
        max_out = self.mlp(self.gmp(x))
        return torch.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """SA: Channel Avg+Max Pool → 7×7 Conv → Sigmoid"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class DCSA(nn.Module):
    """
    Dual Channel-Spatial Attention (CBAM-style, sequential).
    Channel Attention → Spatial Attention.
    """
    def __init__(self, channels=64, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class EDSRBlock(nn.Module):
    """EDSR residual block: 2×Conv+ReLU, no BN, residual scaling."""
    def __init__(self, channels=64, res_scale=0.1, use_dcsa=True):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.res_scale = res_scale
        self.dcsa = DCSA(channels, reduction=16) if use_dcsa else None

    def forward(self, x):
        residual = self.conv2(nn.functional.relu(self.conv1(x)))
        if self.dcsa is not None:
            residual = self.dcsa(residual)
        return x + residual * self.res_scale


class EDSR_DCSA(nn.Module):
    """
    EDSR-DCSA: EDSR baseline + DCSA attention.
    Channels=64, Blocks=16, res_scale=0.1, Kaiming init.
    ~1.08M parameters (×2).
    """
    def __init__(self, scale=2, n_feats=64, n_blocks=16, n_colors=3, res_scale=0.1):
        super().__init__()
        self.scale = scale

        # Shallow feature extraction
        self.sfe = nn.Conv2d(n_colors, n_feats, 3, padding=1)

        # Deep feature extraction
        self.blocks = nn.ModuleList([
            EDSRBlock(n_feats, res_scale, use_dcsa=True) for _ in range(n_blocks)
        ])
        self.tail = nn.Conv2d(n_feats, n_feats, 3, padding=1)

        # PixelShuffle upsampling (handles any integer scale)
        up_blocks = [nn.Conv2d(n_feats, n_feats * scale**2, 3, padding=1),
                     nn.PixelShuffle(scale)]
        self.upsampler = nn.Sequential(*up_blocks)

        # Reconstruction
        self.recon = nn.Conv2d(n_feats, n_colors, 3, padding=1)

        # Kaiming initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        base = nn.functional.interpolate(x, scale_factor=self.scale, mode='bicubic',
                                          align_corners=False)
        fs = self.sfe(x)
        fd = fs
        for block in self.blocks:
            fd = block(fd)
        fd = self.tail(fd) + fs  # global skip
        up = self.upsampler(fd)
        return self.recon(up) + base
