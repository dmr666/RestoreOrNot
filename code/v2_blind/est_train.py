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
from est_data import make_loader, SynthDegDataset


def make_val_sets(n=400, in_ch=3):
    dg = SynthDegDataset("gc10", V.CLEAN["gc10"] / "train" / "images", n, seed=4242,
                         in_ch=in_ch, rot_aug=False)
    dn = SynthDegDataset("neu", V.CLEAN["neu"] / "train" / "images", n, seed=4243,
                         in_ch=in_ch, rot_aug=False)
    dg.epoch = 999
    dn.epoch = 999
    return dg, dn


@torch.no_grad()
def eval_fixed(model, ds_list, device, batch=64):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot_n = tot_ce = tot_l1_num = tot_l1_den = tot_correct = 0
    for ds in ds_list:
        items = [ds[i] for i in range(len(ds))]
        for i0 in range(0, len(items), batch):
            part = items[i0:i0 + batch]
            x = torch.stack([p[0] for p in part]).to(device)
            yc = torch.tensor([int(p[1]) for p in part]).to(device)
            yr = torch.stack([p[2] for p in part]).to(device)
            m = torch.stack([p[3] for p in part]).to(device)
            logits, reg = model(x)
            tot_ce += float(ce(logits, yc))
            tot_l1_num += float((torch.abs(reg - yr) * m).sum())
            tot_l1_den += float(m.sum())
            tot_correct += int((logits.argmax(1) == yc).sum())
            tot_n += len(part)
    model.train()
    return {"acc": tot_correct / max(tot_n, 1), "ce": tot_ce / max(tot_n, 1),
            "l1": tot_l1_num / max(tot_l1_den, 1.0), "n": tot_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--reg-weight", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-ch", dest="in_ch", type=int, default=3)
    ap.add_argument("--val-n", type=int, default=400)
    ap.add_argument("--out", type=str, default=str(V.EST / "est_v2.pt"))
    ap.add_argument("--log", type=str, default=str(V.LOGS / "est_train_v2.log"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device} torch={torch.__version__} root={V.ROOT}", flush=True)

    steps_each = max(1, args.steps_per_epoch // 2)
    n_each = steps_each * args.batch
    d_g, ld_g = make_loader("gc10", V.CLEAN["gc10"] / "train" / "images", n_each,
                            args.batch, args.workers, seed=1, in_ch=args.in_ch)
    d_n, ld_n = make_loader("neu", V.CLEAN["neu"] / "train" / "images", n_each,
                            args.batch, args.workers, seed=2, in_ch=args.in_ch)
    print(f"[train] gc10 imgs={len(d_g.files)}  neu imgs={len(d_n.files)}  "
          f"steps/epoch={steps_each * 2}  batch={args.batch} valid={args.val_n}x2", flush=True)

    model = DegEstimator(width=args.width, cin=args.in_ch).to(device)
    print(f"[train] params={count_params(model):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    logf = open(args.log, "a", encoding="utf-8")
    t0 = time.time()
    vds = make_val_sets(args.val_n, args.in_ch)
    best_score = -1e9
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs = x.size(0)
            run_loss += float(loss.item()) * bs
            run_ce += float(loss_ce.item()) * bs
            run_l1 += float(l1.item()) * bs
            run_acc += float((logits.argmax(1) == ycls).float().sum().item())
            n_seen += bs
            if (step + 1) % 200 == 0 or step == steps_each * 2 - 1:
                el = time.time() - t0
                msg = (f"[ep {ep + 1}/{args.epochs} step {step + 1}/{steps_each * 2}] "
                       f"loss={run_loss / n_seen:.4f} ce={run_ce / n_seen:.4f} "
                       f"l1={run_l1 / n_seen:.4f} acc={run_acc / n_seen:.3f} "
                       f"lr={sched.get_last_lr()[0]:.2e} t={el:.0f}s")
                print(msg, flush=True)
                logf.write(msg + "\n")
                logf.flush()
        sched.step()
        vm = eval_fixed(model, vds, device)
        score = vm["acc"] - 0.5 * vm["l1"]
        msg = (f"[ep {ep + 1}/{args.epochs} VAL] acc={vm['acc']:.3f} ce={vm['ce']:.4f} "
               f"l1={vm['l1']:.4f} score={score:.3f} t={time.time() - t0:.0f}s")
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
        if score > best_score:
            best_score = score
            ckpt = {"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "width": args.width, "n_cls": 5, "n_reg": 5, "in_ch": args.in_ch,
                    "epoch": ep + 1, "val": vm, "args": vars(args)}
            torch.save(ckpt, args.out)
            print(f"[train] saved best -> {args.out} (ep {ep + 1}, score={score:.3f})", flush=True)

    meta = {"out": args.out, "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch,
            "batch": args.batch, "seed": args.seed, "width": args.width,
            "params": count_params(model), "wall_s": round(time.time() - t0, 1),
            "device": device, "best_score": best_score}
    with open(V.OUT / "est_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logf.close()
    print("[train] DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
