#!/usr/bin/env python3
"""
Evaluate EDSR-DCSA v2 on 5 standard SR benchmarks (Set5/Set14/BSD100/Urban100/Manga109).
PSNR (Y channel) + SSIM. data_range=1.0 (正确范围, 非 255).
Usage:
  python eval_edsr_dcsa_v2.py --ckpt checkpoints/edsr_dcsa_v2/edsr_dcsa_v2_x2_best.pth \
      --benchmark_root /path/to/benchmark --scale 2
"""
import os, sys, argparse, glob, math
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.edsr_dcsa_v2 import EDSR_DCSA

BENCHMARKS = ['Set5', 'Set14', 'BSD100', 'Urban100', 'Manga109']


def rgb_to_y(img):
    if img.ndim == 3 and img.shape[0] == 3:
        return 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    return img


def calc_psnr(pred, target):
    pred_y = rgb_to_y(pred.clamp(0, 1)).numpy()
    tgt_y = rgb_to_y(target.clamp(0, 1)).numpy()
    mse = np.mean((pred_y - tgt_y) ** 2)
    return 20 * math.log10(1.0) - 10 * math.log10(max(mse, 1e-10))


def calc_ssim(pred, target):
    from skimage.metrics import structural_similarity
    pred_y = rgb_to_y(pred.clamp(0, 1)).numpy()
    tgt_y = rgb_to_y(target.clamp(0, 1)).numpy()
    return structural_similarity(pred_y, tgt_y, data_range=1.0)


class BenchmarkDataset(Dataset):
    def __init__(self, hr_dir, scale=2):
        self.files = sorted(glob.glob(os.path.join(hr_dir, '*.*')))
        self.files = [f for f in self.files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert('RGB')
        w, h = hr.size
        hr = hr.crop((0, 0, w - w % self.scale, h - h % self.scale))
        hr_t = TF.to_tensor(hr)
        lr_t = torch.nn.functional.interpolate(hr_t.unsqueeze(0), scale_factor=1/self.scale,
                                                mode='bicubic', align_corners=False).squeeze(0)
        return lr_t, hr_t


def evaluate_benchmark(model, loader, device):
    model.eval()
    psnrs, ssims = [], []
    with torch.no_grad():
        for lr, hr in loader:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr).clamp(0, 1)
            for i in range(sr.size(0)):
                psnrs.append(calc_psnr(sr[i].cpu(), hr[i].cpu()))
                ssims.append(calc_ssim(sr[i].cpu(), hr[i].cpu()))
    return np.mean(psnrs), np.mean(ssims)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--benchmark_root', required=True)
    p.add_argument('--scale', type=int, default=2)
    p.add_argument('--n_feats', type=int, default=64)
    p.add_argument('--n_blocks', type=int, default=16)
    p.add_argument('--res_scale', type=float, default=0.1)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 从 checkpoint 读 config (如果有), 否则用命令行参数
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt.get('config', {})
    n_feats = cfg.get('n_feats', args.n_feats)
    n_blocks = cfg.get('n_blocks', args.n_blocks)
    res_scale = cfg.get('res_scale', args.res_scale)

    model = EDSR_DCSA(scale=args.scale, n_feats=n_feats, n_blocks=n_blocks,
                      res_scale=res_scale).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded {args.ckpt}")
    print(f"  config: scale={args.scale}, n_feats={n_feats}, n_blocks={n_blocks}, res_scale={res_scale}")
    print(f"  epoch={ckpt.get('epoch', '?')}, val_psnr={ckpt.get('psnr', '?')}")
    print()

    print(f"{'Benchmark':<12}{'PSNR(dB)':>12}{'SSIM':>10}")
    print('-' * 34)
    results = {}
    for name in BENCHMARKS:
        d = os.path.join(args.benchmark_root, name)
        if not os.path.isdir(d):
            print(f"{name:<12}{'N/A (dir not found)':>12}")
            continue
        ds = BenchmarkDataset(d, scale=args.scale)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
        psnr, ssim = evaluate_benchmark(model, loader, device)
        results[name] = (psnr, ssim)
        print(f"{name:<12}{psnr:>10.4f}{ssim:>10.4f}")

    print('-' * 34)
    print("\nAll results (dict):")
    for k, v in results.items():
        print(f"  {k}: PSNR={v[0]:.4f}, SSIM={v[1]:.4f}")


if __name__ == '__main__':
    main()
