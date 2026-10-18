# -*- coding: utf-8 -*-
"""论文五 · 学习式复原臂(统一接口,输出与原图**同尺寸** uint8 BGR)

为什么统一成"同尺寸":
本课题的自变量是"是否复原",不是"是否改变输入分辨率"。检测器固定 imgsz=640,
若把复原输出直接放大 2x/4x 再送检测器,分辨率与有效感受野同时变了,与经典臂/不处理格不可比。
因此 SR 类臂一律采用**先上采样、再缩回原尺寸**的落地用法(产线常见做法),并在论文里注明。

已实现(torch,可控):
- edsr:    论文一 EDSR-DCSA, 本机权重, x2
- realesrgan: realesr-general-x4v3(SRVGGNetCompact), x4
- dncnn:   KAIR dncnn_color_blind(17 层,64 通道,无 BN),盲去噪,同尺寸
未实现(ONNX,待服务器上核 IO 后接入):
- nafnet_deblur(ONNX)、swinir_x4(ONNX)

接口:
    R = LearnedArms(weights_dir, device="cuda")
    out_bgr = R.apply(bgr, "edsr")     # 与输入同 H,W
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 论文一 EDSR-DCSA 的**匹配**定义(本地包,相对导入,必须整包引入)
_EDSR_PKG = Path("${PROJECTS_ROOT}/实验环境/论文一_超分辨率/edsr_dcsa")
_EDSR_PKG_FALLBACKS = [
    Path("${RD_ROOT}/src_paper1_edsr"),   # 服务器路径(上传后的位置)
]


def _import_edsr(extra_paths=()):
    for p in list(extra_paths) + [_EDSR_PKG] + _EDSR_PKG_FALLBACKS:
        if (Path(p) / "src" / "model" / "edsr.py").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from src.model import EDSR_DCSA   # noqa: WPS433
    return EDSR_DCSA


# ---------------------------------------------------------------- 结构
class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN 的 x4v3 主干结构(与官方 checkpoint 键名严格对应)。"""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32,
                 upscale=4, act_type="prelu"):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(self._act(act_type, num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(self._act(act_type, num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))

    @staticmethod
    def _act(kind, ch):
        return {"prelu": nn.PReLU(num_parameters=ch), "relu": nn.ReLU(True),
                "leakyrelu": nn.LeakyReLU(0.1, True)}[kind]

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = F.pixel_shuffle(out, self.upscale)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


class DnCNN(nn.Module):
    """KAIR 的 DnCNN(无 BN;输出为**噪声残差**,去噪图 = 输入 - 输出)。"""

    def __init__(self, in_nc=3, out_nc=3, nc=64, nb=17):
        super().__init__()
        layers = [nn.Conv2d(in_nc, nc, 3, 1, 1, bias=False), nn.ReLU(True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, 1, 1, bias=False), nn.ReLU(True)]
        layers += [nn.Conv2d(nc, out_nc, 3, 1, 1, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- 封装
class LearnedArms:
    def __init__(self, weights_dir, device="cuda", edsr_pkg_paths=()):
        self.wd = Path(weights_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._cache = {}
        self._edsr_paths = edsr_pkg_paths

    # ---- 载入
    def _get(self, arm):
        if arm in self._cache:
            return self._cache[arm]
        obj = getattr(self, f"_load_{arm}")()
        self._cache[arm] = obj
        return obj

    def _load_edsr(self):
        EDSR_DCSA = _import_edsr(self._edsr_paths)
        ck = torch.load(self.wd / "paper1_edsr_best.pth", map_location="cpu",
                        weights_only=False)
        cfg = ck["config"]
        net = EDSR_DCSA(n_resblocks=cfg["n_resblocks"], n_feats=cfg["n_feats"],
                        scale=cfg["scale"], use_dcsam=cfg.get("use_dcsam", True),
                        use_denoise=cfg.get("use_denoise", True),
                        use_channel=cfg.get("use_channel", True),
                        use_spatial=cfg.get("use_spatial", True))
        net.load_state_dict(ck["model"], strict=True)
        return net.to(self.device).eval(), int(cfg["scale"])

    def _load_realesrgan(self):
        net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64,
                              num_conv=32, upscale=4, act_type="prelu")
        sd = torch.load(self.wd / "realesr-general-x4v3.pth", map_location="cpu",
                        weights_only=False)
        sd = sd.get("params_ema", sd.get("params", sd))
        net.load_state_dict(sd, strict=True)
        return net.to(self.device).eval(), 4

    def _load_dncnn(self):
        """按 checkpoint 的卷积形状**通用重建**(不猜网络定义,避免键名/层数不匹配)。

        本机这份 dncnn_color_blind.pth 是 20 层、带 bias、键名 `model.N.weight`,
        且网络输出的是**噪声残差**(已实测:加噪 24.65 dB -> x-out 46.16 dB,直接输出仅 4.47 dB)。
        """
        sd = torch.load(self.wd / "dncnn_color_blind.pth", map_location="cpu",
                        weights_only=False)
        sd = sd.get("params", sd)
        prefix = "model." if any(k.startswith("model.") for k in sd) else "net."
        idxs = sorted({int(k.split(".")[1]) for k in sd if k.endswith(".weight")})
        layers = []
        for i, ix in enumerate(idxs):
            w = sd[f"{prefix}{ix}.weight"]
            layers.append(nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], 1,
                                    w.shape[2] // 2,
                                    bias=f"{prefix}{ix}.bias" in sd))
            if i < len(idxs) - 1:
                layers.append(nn.ReLU(True))
        seq = nn.Sequential(*layers)

        class _Wrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                setattr(self, prefix[:-1], m)

            def forward(self, x):
                return getattr(self, prefix[:-1])(x)

        net = _Wrap(seq)
        net.load_state_dict(sd, strict=True)
        return net.to(self.device).eval(), 1

    # ---- 推理
    @torch.no_grad()
    def _run_tiled(self, net, x, scale, tile=384, overlap=48):
        """大图分块推理(2048x1000 走 x2/x4 时一次性前向会爆显存)。

        做法:按 tile 网格切块,每块四周多取 overlap 像素上下文,只把中心区写回;
        之后统一缩回原尺寸(INTER_AREA)时,接缝被平均掉。-- 已在论文里作为实现细节注明。
        """
        h, w = x.shape[-2:]
        if h <= tile and w <= tile:
            return net(x)
        out = torch.zeros((1, 3, h * scale, w * scale), dtype=x.dtype, device=x.device)
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, py1 = max(0, y0 - overlap), min(h, y1 + overlap)
                px0, px1 = max(0, x0 - overlap), min(w, x1 + overlap)
                res = net(x[..., py0:py1, px0:px1])
                ty, tx = (y0 - py0) * scale, (x0 - px0) * scale
                out[..., y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                    res[..., ty:ty + (y1 - y0) * scale, tx:tx + (x1 - x0) * scale]
        return out

    @torch.no_grad()
    def apply(self, bgr: np.ndarray, arm: str) -> np.ndarray:
        net, scale = self._get(arm)
        h, w = bgr.shape[:2]
        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(self.device)
        x = x.permute(2, 0, 1).float().unsqueeze(0) / 255.0

        if arm == "dncnn":
            y = x - self._run_tiled(net, x, 1)      # 网络输出噪声残差
        elif scale > 1:
            y = self._run_tiled(net, x, scale)
        else:
            y = self._run_tiled(net, x, 1)

        y = y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        y = (y * 255.0).round().astype(np.uint8)
        y = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
        if y.shape[:2] != (h, w):               # SR 臂:缩回原尺寸
            y = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(y)


def check_dncnn_convention(weights_dir, bgr, sigma=15.0, seed=0):
    """自检:DnCNN 到底是"输出噪声"还是"输出去噪图"。

    做法:合成加噪图,用两种约定各恢复一次,取 PSNR 更高者并返回其名称。
    """
    rng = np.random.default_rng(seed)
    clean = bgr.astype(np.float32)
    noisy = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, 255).astype(np.uint8)
    R = LearnedArms(weights_dir, device="cpu")
    net, _ = R._get("dncnn")
    x = torch.from_numpy(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()
    x = x.unsqueeze(0) / 255.0
    with torch.no_grad():
        out = net(x)
    def psnr(a, b):
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    cand_noise = (x - out).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    cand_img = out.clamp(0, 1)[0].permute(1, 2, 0).numpy()
    g = lambda t: cv2.cvtColor((t * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    p_noise, p_img = psnr(g(cand_noise), clean), psnr(g(cand_img), clean)
    p_noisy = psnr(noisy, clean)
    return {"psnr_noisy": round(p_noisy, 2), "psnr_if_noise": round(p_noise, 2),
            "psnr_if_image": round(p_img, 2),
            "winner": "输出噪声(x-out)" if p_noise >= p_img else "输出去噪图(x)"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    img = np.full((128, 128, 3), 120, np.uint8)
    img[40:90, 40:90] = 200
    res = check_dncnn_convention(a.weights, img)
    for k, v in res.items():
        print(f"  {k}: {v}")
