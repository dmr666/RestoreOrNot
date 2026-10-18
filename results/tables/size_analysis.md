# 逐尺寸分析(AP50_s / m / l,eq640 口径)

保留率 = 该档 AP50 / **干净基线** AP50(>100% 表示该尺寸档反而变好);`--` 表示该尺寸桶为空(不是 0 分)。

## A0. GT 分档样本量(eq640 面积空间,判定 AP50_s/m/l 是否稳)

| 数据集 | small (<32²) | medium (32²–96²) | large (>96²) | 合计 | small 占比 |
|---|---|---|---|---|---|
| gc10 | 128 | 190 | 251 | 569 | 22.5% |
| neu | 0 | 32 | 344 | 376 | 0.0% |

## A. 退化对三种尺寸的影响(不处理)

| 数据集 | 族 | 档 | AP50_s | AP50_m | AP50_l | 小目标保留 | 大目标保留 | 小/大 保留比 |
|---|---|---|---|---|---|---|---|---|
| gc10 | 离焦 | mild | 0.683 | 0.570 | 0.541 | 145% | 86% | 1.68 |
| gc10 | 离焦 | moderate | 0.610 | 0.491 | 0.405 | 130% | 65% | 2.01 |
| gc10 | 离焦 | severe | 0.389 | 0.324 | 0.242 | 83% | 39% | 2.14 |
| gc10 | 运动 | mild | 0.527 | 0.515 | 0.503 | 112% | 80% | 1.40 |
| gc10 | 运动 | moderate | 0.584 | 0.426 | 0.353 | 124% | 56% | 2.21 |
| gc10 | 运动 | severe | 0.125 | 0.291 | 0.216 | 27% | 34% | 0.77 |
| gc10 | 低照度+噪声 | mild | 0.553 | 0.644 | 0.496 | 118% | 79% | 1.49 |
| gc10 | 低照度+噪声 | moderate | 0.350 | 0.463 | 0.356 | 74% | 57% | 1.31 |
| gc10 | 低照度+噪声 | severe | 0.101 | 0.290 | 0.172 | 22% | 28% | 0.78 |
| gc10 | 雾 | mild | 0.618 | 0.506 | 0.461 | 131% | 74% | 1.79 |
| gc10 | 雾 | moderate | 0.507 | 0.412 | 0.370 | 108% | 59% | 1.82 |
| gc10 | 雾 | severe | 0.300 | 0.277 | 0.277 | 64% | 44% | 1.45 |
| neu | 离焦 | mild | -- | 0.310 | 0.713 | -- | 82% | -- |
| neu | 离焦 | moderate | -- | 0.122 | 0.496 | -- | 57% | -- |
| neu | 离焦 | severe | -- | 0.073 | 0.378 | -- | 44% | -- |
| neu | 运动 | mild | -- | 0.239 | 0.663 | -- | 77% | -- |
| neu | 运动 | moderate | -- | 0.105 | 0.469 | -- | 54% | -- |
| neu | 运动 | severe | -- | 0.036 | 0.290 | -- | 33% | -- |
| neu | 低照度+噪声 | mild | -- | 0.520 | 0.764 | -- | 88% | -- |
| neu | 低照度+噪声 | moderate | -- | 0.404 | 0.642 | -- | 74% | -- |
| neu | 低照度+噪声 | severe | -- | 0.240 | 0.384 | -- | 44% | -- |
| neu | 雾 | mild | -- | 0.381 | 0.792 | -- | 91% | -- |
| neu | 雾 | moderate | -- | 0.205 | 0.607 | -- | 70% | -- |
| neu | 雾 | severe | -- | 0.025 | 0.417 | -- | 48% | -- |

**小/大 保留比 > 1 表示小目标相对更抗退化;>2 或 <0.5 视为显著不对称**。GC10 三档均值:

- 离焦: 1.95
- 运动: 1.46
- 低照度+噪声: 1.19
- 雾: 1.69

## B. 复原臂的 ΔAP50 分尺寸(相对同格不处理)

| 数据集 | 格 | 臂 | 类型 | Δ评分(图像级) | ΔAP50_s | ΔAP50_m | ΔAP50_l |
|---|---|---|---|---|---|---|---|
| gc10 | 离焦 mild | unsharp | classic | +0.0113 | +0.006 | -0.007 | +0.014 |
| gc10 | 离焦 mild | bilateral | classic | -0.0092 | -0.004 | -0.006 | -0.002 |
| gc10 | 离焦 moderate | unsharp | classic | +0.0028 | +0.000 | +0.003 | +0.003 |
| gc10 | 离焦 moderate | bilateral | classic | -0.0035 | +0.000 | -0.005 | -0.008 |
| gc10 | 离焦 severe | clahe | classic | +0.0351 | +0.128 | -0.017 | +0.066 |
| gc10 | 离焦 severe | unsharp | classic | +0.0009 | +0.000 | +0.001 | +0.004 |
| gc10 | 运动 mild | unsharp | classic | +0.0048 | -0.118 | +0.016 | -0.008 |
| gc10 | 运动 mild | bilateral | classic | +0.0007 | -0.000 | -0.004 | -0.013 |
| gc10 | 运动 moderate | unsharp | classic | +0.0030 | +0.006 | +0.006 | +0.001 |
| gc10 | 运动 moderate | bilateral | classic | -0.0010 | +0.002 | -0.000 | -0.001 |
| gc10 | 运动 severe | clahe | classic | +0.0474 | +0.236 | +0.016 | +0.100 |
| gc10 | 运动 severe | unsharp | classic | +0.0000 | +0.000 | -0.000 | +0.001 |
| gc10 | 低照度+噪声 mild | bilateral | classic | +0.0696 | +0.036 | +0.052 | +0.120 |
| gc10 | 低照度+噪声 mild | oracle_brighten | oracle | -0.0156 | -0.006 | -0.073 | +0.008 |
| gc10 | 低照度+噪声 moderate | bilateral | classic | +0.2059 | +0.230 | +0.223 | +0.219 |
| gc10 | 低照度+噪声 moderate | oracle_brighten | oracle | -0.0061 | +0.005 | -0.006 | -0.022 |
| gc10 | 低照度+噪声 severe | bilateral | classic | +0.2237 | +0.142 | +0.240 | +0.224 |
| gc10 | 低照度+噪声 severe | dehaze_dcp | classic | -0.0307 | -0.007 | -0.046 | -0.045 |
| gc10 | 雾 mild | oracle_haze | oracle | +0.1547 | -0.150 | +0.164 | +0.165 |
| gc10 | 雾 mild | brighten | classic | +0.1444 | -0.155 | +0.161 | +0.132 |
| gc10 | 雾 moderate | oracle_haze | oracle | +0.2677 | -0.044 | +0.263 | +0.257 |
| gc10 | 雾 moderate | brighten | classic | +0.2547 | -0.042 | +0.243 | +0.240 |
| gc10 | 雾 severe | oracle_haze | oracle | +0.3762 | +0.166 | +0.392 | +0.351 |
| gc10 | 雾 severe | clahe | classic | +0.3277 | +0.224 | +0.381 | +0.331 |
| neu | 离焦 mild | oracle_deblur | oracle | +0.1338 | -- | +0.345 | +0.161 |
| neu | 离焦 mild | unsharp | classic | +0.0695 | -- | +0.112 | +0.084 |
| neu | 离焦 moderate | oracle_deblur | oracle | +0.3041 | -- | +0.461 | +0.323 |
| neu | 离焦 moderate | unsharp | classic | +0.1421 | -- | +0.193 | +0.132 |
| neu | 离焦 severe | oracle_deblur | oracle | +0.3746 | -- | +0.327 | +0.398 |
| neu | 离焦 severe | unsharp | classic | +0.1185 | -- | +0.042 | +0.128 |
| neu | 运动 mild | unsharp | classic | +0.0544 | -- | +0.154 | +0.049 |
| neu | 运动 mild | oracle_deblur | oracle | +0.0514 | -- | +0.225 | +0.123 |
| neu | 运动 moderate | unsharp | classic | +0.1198 | -- | +0.104 | +0.125 |
| neu | 运动 moderate | oracle_deblur | oracle | +0.0595 | -- | +0.015 | +0.195 |
| neu | 运动 severe | unsharp | classic | +0.1977 | -- | +0.029 | +0.207 |
| neu | 运动 severe | oracle_deblur | oracle | +0.1531 | -- | +0.300 | +0.264 |
| neu | 低照度+噪声 mild | oracle_brighten | oracle | +0.0305 | -- | -0.033 | +0.045 |
| neu | 低照度+噪声 mild | unsharp | classic | -0.1322 | -- | -0.067 | -0.085 |
| neu | 低照度+噪声 moderate | oracle_brighten | oracle | +0.0175 | -- | -0.098 | +0.012 |
| neu | 低照度+噪声 moderate | bilateral | classic | -0.0290 | -- | -0.244 | -0.139 |
| neu | 低照度+噪声 severe | bilateral | classic | +0.1590 | -- | +0.056 | +0.123 |
| neu | 低照度+噪声 severe | oracle_brighten | oracle | -0.0190 | -- | -0.041 | +0.018 |
| neu | 雾 mild | oracle_haze | oracle | +0.1288 | -- | +0.092 | +0.072 |
| neu | 雾 mild | brighten | classic | +0.1057 | -- | +0.090 | +0.058 |
| neu | 雾 moderate | oracle_haze | oracle | +0.2947 | -- | +0.233 | +0.258 |
| neu | 雾 moderate | brighten | classic | +0.2349 | -- | +0.294 | +0.211 |
| neu | 雾 severe | oracle_haze | oracle | +0.4562 | -- | +0.455 | +0.447 |
| neu | 雾 severe | brighten | classic | +0.3280 | -- | +0.310 | +0.357 |
