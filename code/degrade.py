# -*- coding: utf-8 -*-
"""论文五 · 退化合成(确定性、同尺寸)

为什么不用 D:/docter/experiments/utils/degradation.py:
那份是为超分/盲复原用的 Real-ESRGAN 式高阶随机管线(模糊→下采样→噪声→JPEG),
**会改变分辨率**;检测任务的标签是像素坐标,任何几何/尺度变换都会破坏 bbox 对应关系。
本模块只做同尺寸成像退化,保证"只有像质变、几何不变"。

确定性:噪声种子由 (图像名, 退化族, 等级) 派生 -> 任何机器上重跑逐位一致。

接口:degrade(bgr, family, level, name) -> uint8 BGR(H,W,3),尺寸不变。
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

# ---------------------------------------------------------------- 退化族定义
FAMILIES = {
    "defocus": {
        "sigmas": [1.0, 2.0, 3.5],
        "desc": "离焦模糊(高斯核,sigma 单位 px)",
    },
    "motion": {
        "lengths": [9, 15, 25],
        "angle_deg": 0.0,
        "desc": "运动模糊(直线核,0° = 轧制/运动方向,端部做高斯抗锯齿)",
    },
    "lowlight_noise": {
        "gains": [0.50, 0.35, 0.22],
        "noise_sigmas": [4.0, 8.0, 14.0],
        "desc": "低照度(乘性增益)+ 加性高斯噪声(0-255 尺度)",
    },
    "haze": {
        "transmission": [0.75, 0.55, 0.35],
        "A": 0.90,
        "desc": "均匀雾: I = J*t + A*(1-t)(平整钢带表面假设,t 与空间无关)",
    },
}
LEVELS = [1, 2, 3]

# ---------------------------------------------------------------- 校准档位
# 由 scripts/select_levels.py 的输出粘贴填入;证据见 out/level_table.md 与 out/calibration.csv。
# 为什么需要:同一绝对像素的模糊半径,对 2048x1000(GC10)与 200x200(NEU)含义完全不同;
# 档位按 **mAP50 相对跌幅** 标定(默认目标 -15% / -35% / -60%),而不是按像素。
CALIBRATED_LEVELS: dict = {
    # 证据:out/calibration.csv(纯度扫描) + out/level_table.md(选点表)
    #       选点脚本 scripts/select_levels.py(每族目标跌幅见其 FAM_TARGETS)
    # 纪律:改动这里的参数必须同步更新 out/level_table.md —— 否则 CSV 里的
    #       level_params 列与实际执行的档位不一致,证据链就断了。
    "gc10": {   # 2048x1000,目标跌幅 -15/-30/-55(defocus)、-20/-35/-60(motion)等
        "defocus": [{"sigma": 4.0}, {"sigma": 6.0}, {"sigma": 10.0}],          # -14.1 / -29.3 / -57.2 %
        "motion": [{"length": 20, "angle_deg": 0.0},
                   {"length": 30, "angle_deg": 0.0},
                   {"length": 50, "angle_deg": 0.0}],                          # -20.2 / -36.4 / -60.9 %
        "lowlight_noise": [{"gain": 0.60, "noise_sigma": 4.0},
                           {"gain": 0.50, "noise_sigma": 6.0},
                           {"gain": 0.35, "noise_sigma": 10.0}],               # -11.4 / -34.7 / -67.6 %
        "haze": [{"t": 0.65, "A": 0.90}, {"t": 0.55, "A": 0.90},
                 {"t": 0.45, "A": 0.90}],                                      # -25.0 / -42.8 / -60.2 %
    },
    "neu": {    # 200x200
        "defocus": [{"sigma": 0.6}, {"sigma": 0.8}, {"sigma": 1.0}],            # -17.1 / -46.9 / -61.5 %
        "motion": [{"length": 2, "angle_deg": 0.0},
                   {"length": 3, "angle_deg": 0.0},
                   {"length": 5, "angle_deg": 0.0}],                            # -24.1 / -50.2 / -70.6 %
        "lowlight_noise": [{"gain": 0.55, "noise_sigma": 5.0},
                           {"gain": 0.45, "noise_sigma": 7.0},
                           {"gain": 0.35, "noise_sigma": 10.0}],               # -16.0 / -36.2 / -61.6 %
        "haze": [{"t": 0.70, "A": 0.90}, {"t": 0.55, "A": 0.90},
                 {"t": 0.40, "A": 0.90}],                                      # -16.3 / -38.3 / -59.1 %
    },
}


def level_params(family: str, level: int, dataset: str | None = None) -> dict:
    """该族该级的具体参数(供论文表格与 oracle 臂使用,"不手抄")。

    若给出 dataset 且其档位已校准(见 CALIBRATED_LEVELS),**优先用校准值**;
    否则回退到 FAMILIES 的默认档(先导期档位,分辨率未校准)。
    """
    if dataset and family in CALIBRATED_LEVELS.get(dataset, {}):
        table = CALIBRATED_LEVELS[dataset][family]
        if 1 <= level <= len(table):
            return dict(table[level - 1])
    spec = FAMILIES[family]
    i = level - 1
    if family == "defocus":
        return {"sigma": spec["sigmas"][i]}
    if family == "motion":
        return {"length": spec["lengths"][i], "angle_deg": spec["angle_deg"]}
    if family == "lowlight_noise":
        return {"gain": spec["gains"][i], "noise_sigma": spec["noise_sigmas"][i]}
    if family == "haze":
        return {"t": spec["transmission"][i], "A": spec["A"]}
    raise KeyError(family)


def _rng(name: str, family: str, level: int) -> np.random.Generator:
    h = hashlib.md5(f"{name}|{family}|{level}".encode("utf-8")).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    if angle_deg % 360.0:
        M = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5),
                                    angle_deg, 1.0)
        k = cv2.warpAffine(k, M, (length, length))
    k = cv2.GaussianBlur(k, (0, 0), max(0.8, length / 6.0))   # 抗锯齿,避免硬端点
    s = float(k.sum())
    return k / s if s > 0 else k


# ---------------------------------------------------------------- 主接口
def _apply(img: np.ndarray, family: str, p: dict, name: str = "",
           seed_key: str = "", seed_level: int = 1) -> np.ndarray:
    """按显式参数 p 施加退化(内部函数;degrade/degrade_custom 共用)。

    seed_key 非空 -> 噪声种子用 (seed_key, family, 0)(档位扫描的配对噪声规则);
    否则用 (name, family, seed_level) —— 与先导期版本的规则逐位一致,不得改动。
    """
    if family == "defocus":
        out = cv2.GaussianBlur(img, (0, 0), p["sigma"])

    elif family == "motion":
        out = cv2.filter2D(img, -1,
                           _motion_kernel(p["length"], p.get("angle_deg", 0.0)),
                           borderType=cv2.BORDER_REFLECT)

    elif family == "lowlight_noise":
        out = img * p["gain"]
        rng = (_rng(seed_key, family, 0) if seed_key
               else _rng(name, family, seed_level))
        out = out + rng.normal(0.0, p["noise_sigma"], out.shape).astype(np.float32)

    elif family == "haze":
        t, A = p["t"], p["A"]
        out = img * t + A * 255.0 * (1.0 - t)

    else:
        raise KeyError(family)

    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(bgr: np.ndarray, family: str, level: int,
            name: str = "", dataset: str | None = None) -> np.ndarray:
    """对 uint8 BGR 图像施加 family/level 指定的同尺寸退化。

    dataset 给出时使用该数据集**校准后**的档位参数(见 CALIBRATED_LEVELS);
    噪声种子规则为 (图像名, 族, 等级) —— 与先导期一致,逐位可复现。
    """
    if family == "clean":
        return bgr
    return _apply(bgr.astype(np.float32), family,
                  level_params(family, level, dataset), name, seed_level=level)


def degrade_custom(bgr: np.ndarray, family: str, params: dict,
                   name: str = "", seed_key: str = "") -> np.ndarray:
    """用显式参数施加退化(档位校准/敏感性扫描用)。

    seed_key 非空时,同一 seed_key 下不同参数共用**同一噪声实现** ->
    扫描不同强度时噪声是配对的,强度的净效应可分离。
    """
    return _apply(bgr.astype(np.float32), family, params, name, seed_key)


def family_table() -> list:
    """展开成 (family, level, 参数字符串) 的行,供生成表格。"""
    rows = []
    for fam in FAMILIES:
        for lv in LEVELS:
            p = level_params(fam, lv)
            txt = ", ".join(f"{k}={v}" for k, v in p.items())
            rows.append((fam, lv, txt, FAMILIES[fam]["desc"]))
    return rows
