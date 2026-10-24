# 第二检测器对照（YOLOv8s）— 返修弹药，可直接用

日期：2026-10-23　｜　用途：应对"结论是否依赖单一检测器（YOLOv8n）"这一审稿意见
产物：`out/sdet_table.md`（人读）、`out/sdet_table.tex`（可直接插入的表）、
`out/results_rd_sdet.csv`、`out/results_rd_sdet_oracle.csv`（原始逐格）

## 1. 这次做了什么

- **不需要重训**：`论文四` 的 ONNX 目录里已有 YOLOv8s 的 FP32 模型，两个数据集各 5 个种子
  （`gc10_s_base_seed42_fp32.onnx`、`neu_s_base_seed42_fp32.onnx`）。
- 用与主矩阵**逐字段相同**的口径（imgsz 640、conf 0.001、iou 0.7、ONNX FP32、seed 42、COCOeval eq640、
  论文三固定 val 划分）补测 **52 次评测**：
  - 主测 40 格 = 2 数据集 × {clean:0, defocus:2, motion:2, haze:2, lowlight_noise:2} × 4 臂
    （identity / unsharp / clahe / bilateral）
  - 模糊 oracle 12 格 = 2 数据集 × {defocus:2, motion:2} × 3 个已配准逆算子
    （`oracle_deblur_fix`、`oracle_wiener_1e-2`、`oracle_wiener_1e-4`）
- 成本：本机 CPU（i5-1155G7）约 **2 小时**，无需 GPU、无需训练。

## 2. 结果（对着主矩阵同格同臂比）

### 2.1 判定一致性：36/40，且**大于噪声底的全部一致**

| 效应量档位 | 格数 | n/s 判定一致 |
|---|---|---|
| \|Δ\| > 0.086（论文 §4.6 跨种子噪声底上限之上） | 17 | **17/17** |
| 0.029–0.086（噪声底中段） | 7 | 5/7 |
| ≤ 0.029（噪声底以下） | 16 | 14/16 |

**4 处分歧全部落在噪声底以内**（\|Δ\| ≤ 0.043），逐格列出：

| 数据集 | 退化 | 臂 | Δ(n) | Δ(s) | 说明 |
|---|---|---|---|---|---|
| gc10 | clean | bilateral | +0.0054 | −0.0018 | 两侧都贴着 ±0.005 阈值 |
| gc10 | defocus L2 | clahe | −0.0381 | +0.0147 | 均远小于噪声底 0.086 |
| gc10 | motion L2 | unsharp | +0.0030 | +0.0053 | 都在阈值线上 |
| neu | lowlight L2 | bilateral | −0.0290 | +0.0431 | 噪声底以下 |

这一条正好可以自洽引用：**分歧格恰好是论文 §4.6 自己声明"单种子不可判定"的那批格**，
不是检测器造成的，而是实验分辨率不足以判定。

### 2.2 大效应结论原样复现（n → s）

| 结论 | Δ(n) | Δ(s) |
|---|---|---|
| 干净图上用 CLAHE 严重有害 | −0.3037 (GC10) / −0.3534 (NEU) | **−0.3625 / −0.3422** |
| 低照+噪声上 CLAHE 有害 | −0.3111 | **−0.3797** |
| 低照+噪声上 unsharp 有害 | −0.1507 | **−0.1987** |
| 噪声上双边滤波有效 | +0.2059 | **+0.1740** |
| 雾上 CLAHE 有效（NEU） | +0.1888 | **+0.2259** |
| 教科书匹配 DCP 之外，unsharp 在 NEU 模糊上是唯一正效应 | +0.1421 (defocus) / +0.1198 (motion) | **+0.1411 / +0.1708** |

### 2.3 模糊可恢复率（核心头条）在第二检测器上成立

| 数据集 | 退化 L2 | YOLOv8n（论文） | YOLOv8s（本次） |
|---|---|---|---|
| GC10 | defocus | 73% | **73%** |
| GC10 | motion | 69% | **64%** |
| NEU | defocus | 97% | **100%** |
| NEU | motion | 87% | **92%** |

即"模糊在核-纹理尺度比允许的范围内可逆、瓶颈在参数估计"这一结论与检测器容量无关。

## 3. 可直接粘进 response letter 的段落

> **On the second detector.** To check that the conclusions do not hinge on the detector, we
> re-ran a reduced matrix with YOLOv8s (FP32 ONNX, seed 42, identical protocol: imgsz 640,
> conf 0.001, iou 0.7, COCOeval eq640, same fixed val splits): five cells per dataset
> (clean and the L2 level of each degradation family) × four classical arms, plus the three
> registered inverse operators on the two blur cells (52 evaluations). Of the 40 arm-to-cell
> contrasts, 36 reproduce the same helpful / harmful / neutral verdict. All four disagreements
> fall below the cross-seed noise floor reported in Section 4.6 (0.029–0.086 mAP50; the
> largest is 0.043), and **every contrast whose effect exceeds that floor (17 of 17) keeps its
> verdict**. The reversibility result transfers quantitatively: the registered inverse recovers
> 73%, 64%, 100% and 92% of the lost mAP50 on GC10 defocus, GC10 motion, NEU defocus and NEU
> motion, against 73%, 69%, 97% and 87% for YOLOv8n. The new table is Table S1 (we are happy to
> move it into the main text).

## 4. 边界（要如实说明，别过度包装）

- YOLOv8s 是**同一架构的容量变体**（4.2× 参数），能回答"是不是 v8n 太小造成的假象"，
  但**不等于跨架构**。若审稿人进一步要 YOLO11n / RT-DETR，需在 GPU 上训练两个数据集
  （AutoDL 估 2–3 卡时/数据集），本机 CPU 不现实。
- 只补了 L2 一档 + 4 个经典臂；学习式臂（EDSR/Real-ESRGAN/DnCNN）没有在 v8s 上重跑
  （这三臂的结论是"贵且无优势"，与检测器容量关系更弱）。
- 全部为 seed 42 单种子；如果审稿人对第二检测器也要求 5 种子，可直接复用 v8s 的
  seed 7/13/99/2024 模型（同样在 `论文四/onnx`），约再 8 小时 CPU。

## 5. 5 种子版：怎么跑、要多久、预期看到什么

现成件：`scripts/run_sdet_5seed.sh`（批处理）+ `scripts/analyze_sdet_5seed.py`（统计）。
YOLOv8s 的 seed 7/13/99/2024 模型已在 `论文四/onnx`，**无需训练**。

```bash
cd "D:/chinesedoctor/论文五_复原前置评估"
bash scripts/run_sdet_5seed.sh            # 4 个种子 × (2 数据集 × 5 格 × 4 臂 + 2 格 × 3 逆算子)
"D:/chinesedoctor/_venv_metrics/Scripts/python.exe" scripts/analyze_sdet_5seed.py
```

- 规模：52 次评测/种子 × 4 个新种子 = **208 次**；本机 CPU 约 **8 小时**（可中断，已完成的格自动跳过）。
- 产物：`out/results_rd_sdet_5seed.csv`、`out/results_rd_sdet_oracle_5seed.csv`、
  `out/sdet_5seed_table.md`（逐格 mean ± sd + 各种子判定 + 是否稳定）。
- 预期（依据 seed 42 的单种子结果 + 论文 §4.6 的噪声底 0.029–0.086）：
  - |Δ| > 0.086 的 17 格应**全部跨种子稳定**（这些格在 n 上也是 17/17 一致）；
  - 4 处分歧格（|Δ| ≤ 0.043）预计在 5 种子下表现为"判定随种子摆动"，这正好证明它们是噪声，而不是检测器差异；
  - 若某格 mean 与 sd 交错（|mean| − sd < 0.086），统计脚本会单独列出，提示不要在正文里单独解读。
- 写作用法：revision 里若被要求"第二检测器也要多 seed"，直接给这张表 + 一句
  "verdicts are stable for every contrast whose effect exceeds the cross-seed floor"。

注意：`analyze_sdet_5seed.py` 只读 `results_rd_sdet_5seed.csv`，不会污染主矩阵 CSV。
