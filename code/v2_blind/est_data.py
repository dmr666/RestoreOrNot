# -*- coding: utf-8 -*-
"""合成退化训练集（on-the-fly）：干净 train 图 → 随机裁剪 → 随机族/参数退化 → 估计器目标。

- 与论文五同一份 degrade.py（degrade_custom 显式参数），保证训练/测试退化一致；
- GC10：随机 256×256 裁剪；NEU：整幅 200×200；
- 族别先验：clean 12%，其余四族各 22%；参数在 PARAM_RANGES 内均匀采样，
  覆盖并宽于 CALIBRATED_LEVELS（校准档位落在采样区间内部，训练分布比测试更难）。
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

import v2_common as V
import degrade as DG


def imread_u8(p) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"read fail: {p}")
    return img


def crop_to_input(bgr: np.ndarray, in_ch: int = 5) -> np.ndarray:
    """BGR uint8 → (C,H,W) float32：RGB(3) [+ |Sobel_x| + |Sobel_y| 各向异性通道]。"""
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    chans = [rgb[..., 0], rgb[..., 1], rgb[..., 2]]
    if in_ch >= 5:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        chans += [gx, gy]
    return np.ascontiguousarray(np.stack(chans).astype(np.float32))


class SynthDegDataset(torch.utils.data.Dataset):
    def __init__(self, ds: str, img_dir, n_samples: int, seed: int = 0,
                 in_ch: int = 5, rot_aug: bool = False):
        self.ds = ds
        self.files = sorted(p for p in img_dir.iterdir() if p.is_file())
        if not self.files:
            raise RuntimeError(f"no images in {img_dir}")
        self.n = int(n_samples)
        self.seed = int(seed)
        self.crop = V.CROP[ds]
        self.epoch = 0
        self.in_ch = int(in_ch)
        self.rot_aug = bool(rot_aug)

    def set_epoch(self, ep: int):
        self.epoch = int(ep)

    def __len__(self):
        return self.n

    def _sample_params(self, rng, fam: str) -> dict:
        R = V.PARAM_RANGES[self.ds]
        if fam == "defocus":
            return {"sigma": float(rng.uniform(*R["sigma"]))}
        if fam == "motion":
            return {"length": int(round(rng.uniform(*R["length"]))), "angle_deg": 0.0}
        if fam == "lowlight_noise":
            return {"gain": float(rng.uniform(*R["gain"])),
                    "noise_sigma": float(rng.uniform(*R["noise_sigma"]))}
        if fam == "haze":
            return {"t": float(rng.uniform(*R["t"])), "A": V.A_HAZE}
        return {}

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 7919 + idx) & 0xFFFFFFFF)

        p = self.files[int(rng.integers(0, len(self.files)))]
        bgr = imread_u8(p)
        H, W = bgr.shape[:2]
        C = self.crop
        if H > C or W > C:
            if self.ds == "gc10":
                y0 = int(rng.integers(0, H - C + 1)) if H > C else 0
                x0 = int(rng.integers(0, W - C + 1)) if W > C else 0
            else:
                y0 = (H - C) // 2 if H > C else 0
                x0 = (W - C) // 2 if W > C else 0
            bgr = bgr[y0:y0 + C, x0:x0 + C]
        if bgr.shape[0] != C or bgr.shape[1] != C:
            bgr = cv2.resize(bgr, (C, C), interpolation=cv2.INTER_AREA)
        if self.rot_aug:
            k = int(rng.integers(0, 4))
            if k:
                bgr = np.ascontiguousarray(np.rot90(bgr, k))

        u = rng.random()
        if u < 0.15:
            fam = "clean"
            params = {}
            out = bgr
        else:
            fam = V.FAMILIES4[int(rng.integers(0, 4))]
            params = self._sample_params(rng, fam)
            seed_key = f"syn-{self.ds}-{self.seed}-{self.epoch}-{idx}-{int(rng.integers(1 << 30))}"
            out = DG.degrade_custom(bgr, fam, params, name="", seed_key=seed_key)

        x = crop_to_input(out, self.in_ch)

        y = np.zeros(5, dtype=np.float32)
        mask = np.zeros(5, dtype=np.float32)
        for k in V.FAM_DIMS[fam]:
            y[V.REG_KEYS.index(k)] = V.norm_param(self.ds, k, params[k])
            mask[V.REG_KEYS.index(k)] = 1.0

        return (torch.from_numpy(x), torch.tensor(V.FAM_IDX[fam], dtype=torch.long),
                torch.from_numpy(y), torch.from_numpy(mask))


def make_loader(ds: str, img_dir, n_samples: int, batch: int, workers: int, seed: int,
                in_ch: int = 5, rot_aug: bool = False):
    d = SynthDegDataset(ds, img_dir, n_samples, seed=seed, in_ch=in_ch, rot_aug=rot_aug)
    return d, torch.utils.data.DataLoader(
        d, batch_size=batch, shuffle=True, drop_last=True,
        num_workers=workers, persistent_workers=workers > 0, pin_memory=True)
