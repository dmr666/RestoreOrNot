# -*- coding: utf-8 -*-
"""盲退化估计器（小 CNN）：输入退化图的裁剪块，输出 5 类族别 + 5 维参数（归一化到 [0,1]）。

设计要点：
- 全卷积 + 自适应池化 → 对 200×200(NEU) 与 256×256(GC10 中心块) 两种输入都可用；
- 回归归一化以数据集为单位（PARAM_RANGES），推理端按图像几何（宽>512 → gc10）还原；
- 只做"族 + 参数"估计，不做复原；复原沿用论文五已注册的逆算子（Wiener / 精确雾逆 / 增益逆）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _cbr(cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=d * (k // 2), dilation=d, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


class DegEstimator(nn.Module):
    def __init__(self, n_cls: int = 5, n_reg: int = 5, width: int = 24, cin: int = 3):
        super().__init__()
        w = width
        self.cin = int(cin)
        self.stem = _cbr(cin, w, 3, s=2)               # /2
        self.b1 = ResBlock(w)
        self.d1 = _cbr(w, w * 2, 3, s=2)               # /4
        self.b2 = nn.Sequential(ResBlock(w * 2), ResBlock(w * 2))
        self.d2 = _cbr(w * 2, w * 4, 3, s=2)           # /8
        self.b3 = nn.Sequential(ResBlock(w * 4), ResBlock(w * 4))
        self.d3 = _cbr(w * 4, w * 8, 3, s=2)           # /16
        self.b4 = nn.Sequential(ResBlock(w * 8, dilation=2), ResBlock(w * 8))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_cls = nn.Linear(w * 8, n_cls)
        self.head_reg = nn.Linear(w * 8, n_reg)

    def forward(self, x):
        x = self.b4(self.d3(self.b3(self.d2(self.b2(self.d1(self.b1(self.stem(x))))))))
        z = self.pool(x).flatten(1)
        # 回归头用线性输出（不用 sigmoid：早期训练曾出现饱和到 0.93 后梯度消失、无法回调）
        return self.head_cls(z), self.head_reg(z)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
