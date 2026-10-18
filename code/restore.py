# -*- coding: utf-8 -*-
"""论文五 · 复原臂(经典,零依赖;外加"oracle 匹配反演"臂)

设计意图:
- 经典臂模拟产线"随手加个图像增强"的做法(锐化/CLAHE/双边/暗通道去雾/提亮);
- oracle 臂用**已知的退化参数**做匹配反演,回答"如果知道退化是什么,经典反演能捞回多少",
  这是受控实验里的合法上界参考(真实产线不知道退化参数,故 oracle 不作主结论,只作上界)。

接口:restore(bgr, arm, family, level) -> uint8 BGR,尺寸不变。
"""
from __future__ import annotations

import cv2
import numpy as np

import degrade as DG


# ---------------------------------------------------------------- 经典臂
def _identity(bgr, family, level):
    return bgr


def _unsharp(bgr, family, level):
    """USM 锐化(固定强度:sigma=1.5, amount=1.0)。"""
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.5)
    return cv2.addWeighted(bgr, 1.0 + 1.0, blur, -1.0, 0)


def _clahe(bgr, family, level):
    """LAB 的 L 通道做 CLAHE(clipLimit=3.0, tile=8x8)。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((cl.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def _bilateral(bgr, family, level):
    """双边滤波去噪(d=5, sigmaColor=50, sigmaSpace=5);2048x1000 也在百毫秒级。"""
    return cv2.bilateralFilter(bgr, 5, 50, 5)


def _dehaze_dcp(bgr, family, level):
    """暗通道先验去雾(He 2009 的紧凑实现;软抠图用高斯平滑近似,已在文中标注)。

    参数按图对角线定尺度(而非绝对像素):透射率图的平滑尺度应相对图像尺寸不变,
    否则同一 patch=15 对 2048x1000 是 0.7% 图宽、对 200x200 是 7.5% 图宽,是小图上的尺度错配。
    """
    h, w = bgr.shape[:2]
    diag = float(np.hypot(h, w))
    patch = max(3, int(round(0.008 * diag)) | 1)      # 对角线的 0.8%,取奇数
    radius = max(2.0, 0.020 * diag)
    omega, t0 = 0.95, 0.10

    img = bgr.astype(np.float32) / 255.0
    dark = cv2.erode(np.min(img, axis=2), np.ones((patch, patch), np.uint8))

    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = img.reshape(-1, 3)[idx].mean(axis=0)
    A = np.maximum(A, 1e-3)

    norm = img / A
    darkn = cv2.erode(np.min(norm, axis=2), np.ones((patch, patch), np.uint8))
    t = np.clip(1.0 - omega * darkn, t0, 1.0)
    t = cv2.GaussianBlur(t, (0, 0), max(1.0, radius / 3.0))

    out = (img - A) / np.maximum(t[..., None], t0) + A
    return (np.clip(out, 0, 1) * 255.0).astype(np.uint8)


def _brighten(bgr, family, level, gamma=1.0 / 0.45):
    """固定提亮(伽马 1/0.45):模拟产线"把图调亮"的常见处置。"""
    lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0).astype(np.uint8)
    return cv2.LUT(bgr, lut)


# ---------------------------------------------------------------- oracle 臂
def _oracle_deblur(bgr, family, level, dataset=None):
    """已知退化核的维纳反卷积(仅对 defocus/motion 有定义)。"""
    if family == "defocus":
        sigma = DG.level_params(family, level, dataset)["sigma"]
        k = cv2.getGaussianKernel(max(3, int(6 * sigma) | 1), sigma)
        k = (k @ k.T).astype(np.float32)
    elif family == "motion":
        p = DG.level_params(family, level, dataset)
        k = DG._motion_kernel(p["length"], p["angle_deg"])
    else:
        return bgr

    img = bgr.astype(np.float32) / 255.0
    K = np.fft.fft2(k, s=img.shape[:2])
    NSR = 1e-3                                   # 噪声/信号功率比,固定值(文档化)
    out = np.empty_like(img)
    for c in range(3):
        G = np.fft.fft2(img[..., c])
        F = np.conj(K) / (np.abs(K) ** 2 + NSR) * G
        out[..., c] = np.real(np.fft.ifft2(F))
    return (np.clip(out, 0, 1) * 255.0).astype(np.uint8)


def _oracle_haze(bgr, family, level, dataset=None):
    """已知 t 与 A 的精确反演: J = (I - A(1-t)) / t(对 haze 有效)。"""
    if family != "haze":
        return bgr
    p = DG.level_params(family, level, dataset)
    t, A = p["t"], p["A"]
    img = bgr.astype(np.float32)
    out = (img - A * 255.0 * (1.0 - t)) / t
    return np.clip(out, 0, 255).astype(np.uint8)


def _oracle_brighten(bgr, family, level, dataset=None):
    """已知增益的精确反演(1/gain);噪声不可逆,故不等于原始图。"""
    if family != "lowlight_noise":
        return bgr
    gain = DG.level_params(family, level, dataset)["gain"]
    return np.clip(bgr.astype(np.float32) / gain, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 派发表
# oracle 臂需要 dataset(以解析校准档位);经典臂不需要 -> 在 restore() 里分派,
# 避免给经典臂加无用参数(显式优于隐式)。
ORACLE_ARMS = {"oracle_deblur", "oracle_haze", "oracle_brighten"}

RESTORE = {
    "identity": _identity,
    "unsharp": _unsharp,
    "clahe": _clahe,
    "bilateral": _bilateral,
    "dehaze_dcp": _dehaze_dcp,
    "brighten": _brighten,
    "oracle_deblur": _oracle_deblur,
    "oracle_haze": _oracle_haze,
    "oracle_brighten": _oracle_brighten,
}


def restore(bgr: np.ndarray, arm: str, family: str, level: int,
            dataset: str | None = None) -> np.ndarray:
    fn = RESTORE.get(arm)
    if fn is None:
        raise KeyError(f"未知复原臂:{arm}")
    out = fn(bgr, family, level, dataset) if arm in ORACLE_ARMS else fn(bgr, family, level)
    return np.ascontiguousarray(out)
