# -*- coding: utf-8 -*-
"""盲逆算子（把"估计出来的参数"喂给论文五已注册的逆算子）。

与论文五 oracle 臂同算子、同超参，只是把真参数换成估计参数：
  - 模糊(defocus/motion) → 配准 Wiener，NSR = 1e-2（论文 oracle (Wiener, blur) 的口径）
  - 雾(haze)            → 精确逆 J=(I-A(1-t))/t，A=0.90（与全部雾格同一常数）
  - 低照度+噪声         → 增益逆 I/gain（噪声不可逆，与 oracle (brighten) 同算子）

两种模式：
  blind_auto  按"预测族"一律施加对应逆（包括把低照度预测成 brighten）——oracle 的盲版;
  blind_gate  选择规则：预测为 clean 或 lowlight_noise 时**不处理**（identity），
              其余族才施加逆 —— 对应论文结论"噪声不可逆、不要默认复原"。
"""
from __future__ import annotations

import cv2
import numpy as np

import v2_common as V
import degrade as DG
import restore as RS

WIENER_NSR = 1e-2


def blur_kernel_from_params(family: str, params: dict) -> np.ndarray | None:
    if family == "defocus":
        sigma = float(np.clip(params.get("sigma", 1.0), 0.3, 30.0))
        ksize = max(3, int(round(6.0 * sigma)) | 1)
        k1 = cv2.getGaussianKernel(ksize, sigma)
        return (k1 @ k1.T).astype(np.float32)
    if family == "motion":
        L = int(np.clip(int(round(params.get("length", 3))), 2, 81))
        ang = float(params.get("angle_deg", 0.0))
        return DG._motion_kernel(L, ang).astype(np.float32)
    return None


def apply_inverse(bgr: np.ndarray, family: str, params: dict, nsr: float = WIENER_NSR) -> np.ndarray:
    if family in ("defocus", "motion"):
        k = blur_kernel_from_params(family, params)
        if k is None:
            return bgr
        img = bgr.astype(np.float32) / 255.0
        return RS._to_u8(RS._wiener_registered(img, k, nsr))
    if family == "haze":
        t = float(np.clip(params.get("t", 1.0), 0.05, 1.0))
        A = float(params.get("A", V.A_HAZE))
        img = bgr.astype(np.float32)
        out = (img - A * 255.0 * (1.0 - t)) / t
        return np.clip(out, 0, 255).astype(np.uint8)
    if family == "lowlight_noise":
        g = float(np.clip(params.get("gain", 1.0), 0.05, 1.0))
        return np.clip(bgr.astype(np.float32) / g, 0, 255).astype(np.uint8)
    return bgr


def params_from_pred(pred: dict) -> dict:
    return {"sigma": pred.get("pred_sigma", 1.0),
            "length": pred.get("pred_length", 3.0),
            "gain": pred.get("pred_gain", 1.0),
            "t": pred.get("pred_t", 1.0),
            "A": V.A_HAZE}


def apply_mode(bgr: np.ndarray, pred: dict | None, mode: str) -> np.ndarray:
    if pred is None:
        return bgr
    fam = pred.get("pred_family", "clean")
    if mode == "gate" and fam in ("clean", "lowlight_noise"):
        return bgr
    return apply_inverse(bgr, fam, params_from_pred(pred))
