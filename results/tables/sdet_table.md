# 第二检测器（YOLOv8s）对照：同格同臂 vs 主矩阵（YOLOv8n）

口径：imgsz 640、conf 0.001、iou 0.7、ONNX FP32、seed 42、COCOeval eq640；Δ = 该臂 mAP50 − 同格 identity（不处理）；|Δ| > 0.005 才判 helpful/harmful。

## 1. 逐格 ΔmAP50 对比（n vs s）

| 数据集 | 退化 | L | 臂 | mAP50(n) | mAP50(s) | Δ(n) | Δ(s) | 判定(n) | 判定(s) |
|---|---|---|---|---|---|---|---|---|---|
| gc10 | clean | 0 | identity | 0.6233 | 0.6380 | +0.0000 | +0.0000 | neutral | neutral |
| gc10 | clean | 0 | unsharp | 0.6233 | 0.6380 | -0.0484 | -0.0432 | harmful | harmful |
| gc10 | clean | 0 | clahe | 0.6233 | 0.6380 | -0.3037 | -0.3625 | harmful | harmful |
| gc10 | clean | 0 | bilateral | 0.6233 | 0.6380 | +0.0054 | -0.0018 | helpful | neutral **≠** |
| gc10 | defocus | 2 | identity | 0.4407 | 0.4355 | +0.0000 | +0.0000 | neutral | neutral |
| gc10 | defocus | 2 | unsharp | 0.4407 | 0.4355 | +0.0028 | +0.0021 | neutral | neutral |
| gc10 | defocus | 2 | clahe | 0.4407 | 0.4355 | -0.0381 | +0.0147 | harmful | helpful **≠** |
| gc10 | defocus | 2 | bilateral | 0.4407 | 0.4355 | -0.0035 | +0.0004 | neutral | neutral |
| gc10 | motion | 2 | identity | 0.3964 | 0.4249 | +0.0000 | +0.0000 | neutral | neutral |
| gc10 | motion | 2 | unsharp | 0.3964 | 0.4249 | +0.0030 | +0.0053 | neutral | helpful **≠** |
| gc10 | motion | 2 | clahe | 0.3964 | 0.4249 | -0.0085 | -0.0053 | harmful | harmful |
| gc10 | motion | 2 | bilateral | 0.3964 | 0.4249 | -0.0010 | -0.0019 | neutral | neutral |
| gc10 | haze | 2 | identity | 0.3563 | 0.2989 | +0.0000 | +0.0000 | neutral | neutral |
| gc10 | haze | 2 | unsharp | 0.3563 | 0.2989 | +0.0515 | +0.0649 | helpful | helpful |
| gc10 | haze | 2 | clahe | 0.3563 | 0.2989 | +0.1924 | +0.2737 | helpful | helpful |
| gc10 | haze | 2 | bilateral | 0.3563 | 0.2989 | -0.0391 | -0.0427 | harmful | harmful |
| gc10 | low-light+noise | 2 | identity | 0.3991 | 0.4477 | +0.0000 | +0.0000 | neutral | neutral |
| gc10 | low-light+noise | 2 | unsharp | 0.3991 | 0.4477 | -0.1507 | -0.1987 | harmful | harmful |
| gc10 | low-light+noise | 2 | clahe | 0.3991 | 0.4477 | -0.3111 | -0.3797 | harmful | harmful |
| gc10 | low-light+noise | 2 | bilateral | 0.3991 | 0.4477 | +0.2059 | +0.1740 | helpful | helpful |
| neu | clean | 0 | identity | 0.7647 | 0.7515 | +0.0000 | +0.0000 | neutral | neutral |
| neu | clean | 0 | unsharp | 0.7647 | 0.7515 | -0.0808 | -0.0623 | harmful | harmful |
| neu | clean | 0 | clahe | 0.7647 | 0.7515 | -0.3534 | -0.3422 | harmful | harmful |
| neu | clean | 0 | bilateral | 0.7647 | 0.7515 | -0.2462 | -0.2318 | harmful | harmful |
| neu | defocus | 2 | identity | 0.4063 | 0.4303 | +0.0000 | +0.0000 | neutral | neutral |
| neu | defocus | 2 | unsharp | 0.4063 | 0.4303 | +0.1421 | +0.1411 | helpful | helpful |
| neu | defocus | 2 | clahe | 0.4063 | 0.4303 | -0.2209 | -0.2755 | harmful | harmful |
| neu | defocus | 2 | bilateral | 0.4063 | 0.4303 | -0.1805 | -0.2166 | harmful | harmful |
| neu | motion | 2 | identity | 0.3811 | 0.3654 | +0.0000 | +0.0000 | neutral | neutral |
| neu | motion | 2 | unsharp | 0.3811 | 0.3654 | +0.1198 | +0.1708 | helpful | helpful |
| neu | motion | 2 | clahe | 0.3811 | 0.3654 | -0.2011 | -0.2320 | harmful | harmful |
| neu | motion | 2 | bilateral | 0.3811 | 0.3654 | -0.1692 | -0.1566 | harmful | harmful |
| neu | haze | 2 | identity | 0.4716 | 0.4481 | +0.0000 | +0.0000 | neutral | neutral |
| neu | haze | 2 | unsharp | 0.4716 | 0.4481 | +0.0420 | +0.0217 | helpful | helpful |
| neu | haze | 2 | clahe | 0.4716 | 0.4481 | +0.1888 | +0.2259 | helpful | helpful |
| neu | haze | 2 | bilateral | 0.4716 | 0.4481 | -0.2019 | -0.1964 | harmful | harmful |
| neu | low-light+noise | 2 | identity | 0.4710 | 0.4300 | +0.0000 | +0.0000 | neutral | neutral |
| neu | low-light+noise | 2 | unsharp | 0.4710 | 0.4300 | -0.1653 | -0.2074 | harmful | harmful |
| neu | low-light+noise | 2 | clahe | 0.4710 | 0.4300 | -0.2833 | -0.2908 | harmful | harmful |
| neu | low-light+noise | 2 | bilateral | 0.4710 | 0.4300 | -0.0290 | +0.0431 | harmful | helpful **≠** |

判定一致 **36/40**，Δ 最大偏差 0.0813 mAP50。

## 2. 模糊可恢复率（oracle 取每格最优）

| 数据集 | 退化 | L2 | clean 基线 | 不处理 | oracle 最优 | Δ(oracle) | recovered |
|---|---|---|---|---|---|---|---|
| gc10 | defocus | 2 | 0.6380 | 0.4355 | 0.5832 (oracle_wiener_1e-2) | +0.1477 | 73% |
| gc10 | motion | 2 | 0.6380 | 0.4249 | 0.5610 (oracle_wiener_1e-2) | +0.1361 | 64% |
| neu | defocus | 2 | 0.7515 | 0.4303 | 0.7507 (oracle_wiener_1e-2) | +0.3205 | 100% |
| neu | motion | 2 | 0.7515 | 0.3654 | 0.7224 (oracle_wiener_1e-2) | +0.3569 | 92% |

对照论文（YOLOv8n）的同格恢复率：GC10 defocus 73%、GC10 motion 69%、NEU defocus 97%、NEU motion 87%。本次 YOLOv8s：gc10 defocus 73%, gc10 motion 64%, neu defocus 100%, neu motion 92%。

