# -*- coding: utf-8 -*-
"""训练盲退化估计器（GPU / CPU 均可；AutoDL 4090 上约数分钟）。

用法（服务器）：
  cd /root/rd_paper5/scripts_v2
  export RD_ROOT=/root/rd_paper5 RD_SCRIPTS=/root/rd_paper5/rd
  python est_train.py --epochs 10 --steps-per-epoch 1000 --batch 32 --workers 8 \
      --out /root/rd_paper5/est/est_v1.pt

每步交替取 GC10 / NEU 各一批（两数据集图像尺寸不同：256 vs 200，因此不能混批）。
损失 = CE(族别) + 4 × mask-L1(归一化参数，仅真族对应的参数维)。
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

import v2_common as V
from est_model import DegEstimator, count_params
from est_data import make_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--reg-weight", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(V.EST / "est_v1.pt"))
    ap.add_argument("--log", type=str, default=str(V.LOGS / "est_train.log"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device} torch={torch.__version__} root={V.ROOT}", flush=True)

    steps_each = max(1, args.steps_per_epoch // 2)
    n_each = steps_each * args.batch
    d_g, ld_g = make_loader("gc10", V.CLEAN["gc10"] / "train" / "images", n_each,
                            args.batch, args.workers, seed=1)
    d_n, ld_n = make_loader("neu", V.CLEAN["neu"] / "train" / "images", n_each,
                            args.batch, args.workers, seed=2)
    print(f"[train] gc10 imgs={len(d_g.files)}  neu imgs={len(d_n.files)}  "
          f"steps/epoch={steps_each * 2}  batch={args.batch}", flush=True)

    model = DegEstimator(width=args.width).to(device)
    print(f"[train] params={count_params(model):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    logf = open(args.log, "a", encoding="utf-8")
    t0 = time.time()
    best = None
    for ep in range(args.epochs):
        d_g.set_epoch(ep)
        d_n.set_epoch(ep)
        it_g, it_n = iter(ld_g), iter(ld_n)
        model.train()
        run_loss = run_ce = run_l1 = 0.0
        run_acc = 0.0
        n_seen = 0
        for step in range(steps_each * 2):
            batch = next(it_g) if step % 2 == 0 else next(it_n)
            x, ycls, yreg, mask = [b.to(device, non_blocking=True) for b in batch]
            logits, reg = model(x)
            loss_ce = ce(logits, ycls)
            l1 = (torch.abs(reg - yreg) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = loss_ce + args.reg_weight * l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = x.size(0)
            run_loss += float(loss.item()) * bs
            run_ce += float(loss_ce.item()) * bs
            run_l1 += float(l1.item()) * bs
            run_acc += float((logits.argmax(1) == ycls).float().sum().item())
            n_seen += bs
            if (step + 1) % 100 == 0 or step == steps_each * 2 - 1:
                el = time.time() - t0
                msg = (f"[ep {ep + 1}/{args.epochs} step {step + 1}/{steps_each * 2}] "
                       f"loss={run_loss / n_seen:.4f} ce={run_ce / n_seen:.4f} "
                       f"l1={run_l1 / n_seen:.4f} acc={run_acc / n_seen:.3f} "
                       f"lr={sched.get_last_lr()[0]:.2e} t={el:.0f}s")
                print(msg, flush=True)
                logf.write(msg + "\n")
                logf.flush()
        sched.step()
        ckpt = {"state_dict": model.state_dict(), "width": args.width,
                "n_cls": 5, "n_reg": 5, "epoch": ep + 1, "args": vars(args)}
        torch.save(ckpt, args.out)
        best = args.out
        print(f"[train] saved {args.out} after ep {ep + 1} (total {time.time() - t0:.0f}s)", flush=True)

    meta = {"out": args.out, "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch,
            "batch": args.batch, "seed": args.seed, "width": args.width,
            "params": count_params(model), "wall_s": round(time.time() - t0, 1),
            "device": device}
    with open(V.OUT / "est_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logf.close()
    print("[train] DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
