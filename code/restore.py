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
ORACLE_ARMS = {"oracle_deblur", "oracle_haze", "oracle_brighten",
               "oracle_deblur_fix", "oracle_wiener_1e-1", "oracle_wiener_1e-2",
               "oracle_wiener_1e-4", "oracle_rl_10", "oracle_rl_30"}


# ---------------------------------------------------------------- 反卷积(返修新增)
# 背景:原 _oracle_deblur 把核直接放在数组左上角做 FFT(未移位),等价于用
# **平移了半个核长**的算子反卷积,输出图相对 GT 标签有 (kh//2, kw//2) 的位移
# (实测 gc10 defocus L2 sigma=6 -> 偏移 18 px)。下列函数修正了配准:
# 先把核用 roll 移到频谱原点(等价 ifftshift),再反卷积。
def _blur_kernel(family: str, level: int, dataset: str | None) -> np.ndarray | None:
    if family == "defocus":
        sigma = DG.level_params(family, level, dataset)["sigma"]
        k1 = cv2.getGaussianKernel(max(3, int(6 * sigma) | 1), sigma)
        return (k1 @ k1.T).astype(np.float32)
    if family == "motion":
        p = DG.level_params(family, level, dataset)
        return DG._motion_kernel(p["length"], p["angle_deg"]).astype(np.float32)
    return None


def _kernel_at_origin(k: np.ndarray, H: int, W: int) -> np.ndarray:
    """零填充到 (H,W) 并把核中心 roll 到 (0,0),供循环卷积使用。"""
    kp = np.zeros((H, W), np.float32)
    kh, kw = k.shape
    kp[:kh, :kw] = k
    return np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))


def _wiener_registered(img: np.ndarray, k: np.ndarray, nsr: float) -> np.ndarray:
    """配准正确的 Wiener 反卷积(torch rfft2 批量三通道,约 0.09 s/张 2048x1000)。"""
    H, W = img.shape[:2]
    kp = _kernel_at_origin(k, H, W)
    try:
        import torch
        K = torch.fft.rfft2(torch.from_numpy(kp))
        G = torch.fft.rfft2(torch.from_numpy(img.transpose(2, 0, 1).copy()))
        F = torch.conj(K) / (K.real ** 2 + K.imag ** 2 + nsr) * G
        out = torch.fft.irfft2(F, s=(H, W)).numpy().transpose(1, 2, 0)
    except Exception:
        K = np.fft.fft2(kp)
        out = np.empty_like(img)
        for c in range(3):
            G = np.fft.fft2(img[..., c])
            out[..., c] = np.real(np.fft.ifft2(np.conj(K) / (np.abs(K) ** 2 + nsr) * G))
    return out


def _rl_registered(img: np.ndarray, k: np.ndarray, iters: int) -> np.ndarray:
    """配准正确的 Richardson-Lucy(真核,非盲;边缘复制填充抑制边界振铃)。"""
    H, W = img.shape[:2]
    r = max(k.shape[0], k.shape[1]) // 2 + 1
    g = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    gh, gw = g.shape[:2]
    kp = _kernel_at_origin(k, gh, gw)
    try:
        import torch
        G = torch.from_numpy(g.transpose(2, 0, 1).copy())
        K = torch.fft.rfft2(torch.from_numpy(kp))
        Kc = torch.conj(K)
        u = G.clone()
        for _ in range(iters):
            est = torch.fft.irfft2(torch.fft.rfft2(u) * K, s=(gh, gw))
            ratio = G / torch.clamp(est, min=1e-6)
            u = u * torch.fft.irfft2(torch.fft.rfft2(ratio) * Kc, s=(gh, gw))
            u = torch.clamp(u, 0.0, 2.0)
        out = u.numpy()[:, r:r + H, r:r + W].transpose(1, 2, 0)
    except Exception:
        K = np.fft.rfft2(kp)
        Kc = np.conj(K)
        out = np.empty_like(img)
        for c in range(3):
            gc = g[..., c]
            u = gc.copy()
            for _ in range(iters):
                est = np.fft.irfft2(np.fft.rfft2(u) * K, s=(gh, gw))
                ratio = gc / np.maximum(est, 1e-6)
                u = u * np.fft.irfft2(np.fft.rfft2(ratio) * Kc, s=(gh, gw))
                np.clip(u, 0.0, 2.0, out=u)
            out[..., c] = u[r:r + H, r:r + W]
    return out


def _to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _make_wiener_arm(nsr: float, family_filter=None):
    def fn(bgr, family, level, dataset=None):
        k = _blur_kernel(family, level, dataset)
        if k is None:
            return bgr
        img = bgr.astype(np.float32) / 255.0
        return _to_u8(_wiener_registered(img, k, nsr))
    return fn


def _make_rl_arm(iters: int):
    def fn(bgr, family, level, dataset=None):
        k = _blur_kernel(family, level, dataset)
        if k is None:
            return bgr
        img = bgr.astype(np.float32) / 255.0
        return _to_u8(_rl_registered(img, k, iters))
    return fn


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
    # 返修新增:配准正确的反卷积族(M2)
    "oracle_deblur_fix": _make_wiener_arm(1e-3),
    "oracle_wiener_1e-1": _make_wiener_arm(1e-1),
    "oracle_wiener_1e-2": _make_wiener_arm(1e-2),
    "oracle_wiener_1e-4": _make_wiener_arm(1e-4),
    "oracle_rl_10": _make_rl_arm(10),
    "oracle_rl_30": _make_rl_arm(30),
}


def restore(bgr: np.ndarray, arm: str, family: str, level: int,
            dataset: str | None = None) -> np.ndarray:
    fn = RESTORE.get(arm)
    if fn is None:
        raise KeyError(f"未知复原臂:{arm}")
    out = fn(bgr, family, level, dataset) if arm in ORACLE_ARMS else fn(bgr, family, level)
    return np.ascontiguousarray(out)
