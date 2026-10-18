"""
EDSR-DCSA v2: EDSR + Denoising Channel-Spatial Attention (DCSAM).

论文一核心创新（从 dcsam.py 原始设计恢复）:
  - NoiseEstimator: 噪声估计 + 软阈值去噪  z' = z - lambda * sigma * sign(z - mu)
  - DepthwiseSeparableDenoiseConv: 深度可分离去噪卷积（dwconv + 去噪偏置 + pwconv）
  - 融合: F' = F ⊙ Mc ⊙ Ms (并联, 非 CBAM 式串联)

相比旧版 CBAM 简化的关键区别:
  1. 保留去噪机制 (DnA + CAViT 融合) —— 论文一的核心创新点
  2. 空间分支用深度可分离去噪卷积 (非 7x7 普通卷积)
  3. 并联融合 (非串联)
  4. 标准 EDSR 结构 (无 bicubic 全局残差), res_scale=0.1 (EDSR 原文值)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseEstimator(nn.Module):
    """噪声水平估计 + 软阈值去噪。

    通过统计特征的全局均值和方差估计噪声水平,
    当噪声水平高时自动增强去噪强度。
    """
    def __init__(self, channels):
        super().__init__()
        # 可学习的去噪强度参数, 初始 0.1 避免训练初期梯度消失
        self.lam = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # x: (B, C, 1, 1) — GAP 后的输出
        mu = x.mean(dim=1, keepdim=True)      # (B, 1, 1, 1)
        sigma = x.std(dim=1, keepdim=True)    # (B, 1, 1, 1)
        denoised = x - self.lam * sigma * torch.sign(x - mu)
        return denoised


class DepthwiseSeparableDenoiseConv(nn.Module):
    """深度可分离去噪卷积: dwconv -> 去噪偏置 -> pwconv。"""
    def __init__(self, in_channels):
        super().__init__()
        self.dwconv = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                                padding=1, groups=in_channels, bias=False)
        self.denoise_bias = nn.Parameter(torch.zeros(in_channels, 1, 1))
        self.pwconv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.dwconv(x)
        x = x - self.denoise_bias   # 去噪操作
        x = self.pwconv(x)
        return x


class DCSAM(nn.Module):
    """去噪通道-空间双注意力模块 (DCSAM)。

    通道分支: GAP -> 噪声估计去噪 -> FC -> Sigmoid
    空间分支: Max/Avg Pool -> 深度可分离去噪卷积 -> Sigmoid
    融合: F' = F ⊙ Mc ⊙ Ms
    """
    def __init__(self, channels, reduction=16, use_denoise=True):
        super().__init__()
        self.use_denoise = use_denoise

        # 通道注意力分支
        self.gap = nn.AdaptiveAvgPool2d(1)
        if use_denoise:
            self.noise_estimator = NoiseEstimator(channels)
        self.fc1 = nn.Conv2d(channels, max(channels // reduction, 4), 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(max(channels // reduction, 4), channels, 1)
        self.sigmoid_c = nn.Sigmoid()

        # 空间注意力分支
        if use_denoise:
            self.spatial_denoise = DepthwiseSeparableDenoiseConv(2)
        else:
            self.spatial_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid_s = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力
        z = self.gap(x)
        if self.use_denoise:
            z = self.noise_estimator(z)
        mc = self.sigmoid_c(self.fc2(self.relu(self.fc1(z))))  # (B,C,1,1)

        # 空间注意力
        max_out, _ = x.max(dim=1, keepdim=True)   # (B,1,H,W)
        avg_out = x.mean(dim=1, keepdim=True)     # (B,1,H,W)
        pool = torch.cat([max_out, avg_out], dim=1)  # (B,2,H,W)
        if self.use_denoise:
            ms = self.sigmoid_s(self.spatial_denoise(pool))
        else:
            ms = self.sigmoid_s(self.spatial_conv(pool))

        # 双注意力并联融合
        return x * mc * ms


class ResBlock(nn.Module):
    """带 DCSAM 去噪注意力的 EDSR 残差块 (无 BN, 残差缩放)。"""
    def __init__(self, n_feats=64, res_scale=0.1, use_dcsam=True, use_denoise=True):
        super().__init__()
        self.res_scale = res_scale
        self.use_dcsam = use_dcsam
        self.conv1 = nn.Conv2d(n_feats, n_feats, 3, padding=1)
        self.conv2 = nn.Conv2d(n_feats, n_feats, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        if use_dcsam:
            self.dcsam = DCSAM(n_feats, use_denoise=use_denoise)

    def forward(self, x):
        residual = self.conv2(self.relu(self.conv1(x)))
        if self.use_dcsam:
            residual = self.dcsam(residual)
        return x + residual * self.res_scale


class EDSR_DCSA(nn.Module):
    """EDSR-DCSA v2: EDSR 基线 + DCSAM 去噪注意力。

    标准 EDSR 结构: 浅层特征 -> 深层残差块(含 DCSAM) -> 全局跳跃 -> PixelShuffle。
    无 bicubic 全局残差, res_scale=0.1 (EDSR 原文)。
    """
    def __init__(self, scale=2, n_feats=64, n_blocks=16, n_colors=3,
                 res_scale=0.1, use_dcsam=True, use_denoise=True):
        super().__init__()
        self.scale = scale
        self.res_scale = res_scale

        # 浅层特征提取
        self.head = nn.Conv2d(n_colors, n_feats, 3, padding=1)

        # 深层特征提取
        self.blocks = nn.ModuleList([
            ResBlock(n_feats, res_scale, use_dcsam, use_denoise)
            for _ in range(n_blocks)
        ])
        self.body_tail = nn.Conv2d(n_feats, n_feats, 3, padding=1)

        # 上采样 (PixelShuffle, 通用 scale)
        self.upsampler = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * scale ** 2, 3, padding=1),
            nn.PixelShuffle(scale),
        )

        # 重建
        self.recon = nn.Conv2d(n_feats, n_colors, 3, padding=1)

        # Kaiming 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x 为 LR 输入, 通过 PixelShuffle 完成 scale 倍上采样 (无 bicubic 预上采样)
        fs = self.head(x)
        fd = fs
        for block in self.blocks:
            fd = block(fd)
        fd = self.body_tail(fd) + fs   # 全局跳跃连接
        up = self.upsampler(fd)
        return self.recon(up)


if __name__ == '__main__':
    model = EDSR_DCSA(scale=2, n_feats=64, n_blocks=16)
    params = sum(p.numel() for p in model.parameters())
    print(f"EDSR-DCSA v2 (x2, 16 blocks, 64 feats): {params:,} params ({params/1e6:.2f}M)")
    x = torch.randn(1, 3, 96, 96)
    out = model(x)
    print(f"Input {x.shape} -> Output {out.shape}")

    # 基线 EDSR (无 DCSAM) 参数量对比
    base = EDSR_DCSA(scale=2, n_feats=64, n_blocks=16, use_dcsam=False)
    base_params = sum(p.numel() for p in base.parameters())
    print(f"EDSR 基线: {base_params:,} params ({base_params/1e6:.2f}M)")
    print(f"DCSAM 增加: {(params-base_params)/1e6:.4f}M ({(params-base_params)/base_params*100:.1f}%)")
